import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from rapid_mlx.byom import preflight
from rapid_mlx.model_aliases import resolve_profile
from rapid_mlx.recommendations import fitting_pick, load_recommendation_tiers

pytestmark = pytest.mark.catalog_memory_preflight

# Captured at import time: the ``offline_preflight`` fixture below mocks
# ``preflight._emit_rejection`` for every test in this module.
_REAL_EMIT_REJECTION = preflight._emit_rejection

GIB = 1 << 30
_REAL_PROBE = preflight._mlx_recommended_working_set_bytes


@pytest.fixture(autouse=True)
def offline_preflight(monkeypatch, request):
    monkeypatch.setattr(preflight, "_mlx_recommended_working_set_bytes", lambda: None)
    if request.node.name != "test_cached_mflux_snapshot_keeps_floor_warning":
        monkeypatch.setattr("rapid_mlx._download_gate.is_repo_cached", lambda _: False)
    calls = []

    def reject(name):
        def lookup(*args, **kwargs):
            calls.append((name, args, kwargs))
            raise RuntimeError("network lookup")

        return lookup

    monkeypatch.setattr("huggingface_hub.model_info", reject("model_info"))
    monkeypatch.setattr(
        "rapid_mlx._download_gate.estimate_repo_size_bytes",
        reject("estimate_repo_size_bytes"),
    )
    with patch.object(preflight, "_emit_rejection") as emit:
        emit.network_calls = calls
        yield emit
    assert not calls, f"Unexpected network lookups: {calls!r}"


def run(alias, ram, monkeypatch, **overrides):
    profile = resolve_profile(alias)
    assert profile is not None
    monkeypatch.setattr(preflight, "physical_ram_bytes", lambda: ram * GIB)
    args = dict(
        command="serve",
        model=profile.hf_path,
        _original_alias=alias,
        no_preflight=False,
        disk_stream=False,
    )
    args.update(overrides)
    preflight.run_cli_preflight(
        SimpleNamespace(**args), spinner_factory=lambda _: nullcontext()
    )


@pytest.mark.parametrize(
    ("alias", "ram"),
    [
        ("lfm2.5-24b-a2b-4bit", 16),
        ("qwen3.8-27b-4bit", 24),
        ("qwen3.8-27b-mixed-3.5bpw", 24),
    ],
)
def test_refuses_before_download(alias, ram, monkeypatch, capsys, offline_preflight):
    with pytest.raises(SystemExit) as exc:
        run(alias, ram, monkeypatch)
    assert exc.value.code == 1
    from rapid_mlx.telemetry import server_start

    assert server_start.exit_reason_for(exc.value) == "memory_refused"
    assert server_start.exit_reason_for(SystemExit(1)) == "exception"
    output = capsys.readouterr().err
    assert "Nothing was downloaded" in output
    pick = output.split("rapid-mlx serve ", 1)[1].split()[0]
    assert pick.casefold() != alias.casefold()
    assert (
        offline_preflight.call_args.args[1].failure_class
        == preflight.INSUFFICIENT_MEMORY
    )


@pytest.mark.parametrize(
    ("alias", "ram"), [("bonsai-27b-2bit", 24), ("qwen3.5-4b-4bit", 16)]
)
def test_fitting_models_pass(alias, ram, monkeypatch):
    run(alias, ram, monkeypatch)


def test_deepseek_v41_resident_memory_admission(monkeypatch, capsys):
    alias = "deepseek-v41-flash-1017"
    monkeypatch.setattr(
        preflight, "_mlx_recommended_working_set_bytes", lambda: int(222.72 * GIB)
    )
    run(alias, 256, monkeypatch)
    fit = preflight.catalog_memory_fit(
        alias, ram_bytes=256 * GIB, recommended_working_set_bytes=int(222.72 * GIB)
    )
    assert (fit.estimate_bytes, fit.estimate_source, fit.fits) == (
        204 * GIB,
        "curated_footprint",
        True,
    )

    monkeypatch.setattr(
        preflight, "_mlx_recommended_working_set_bytes", lambda: 192 * GIB
    )
    with pytest.raises(SystemExit):
        run(alias, 256, monkeypatch)
    assert f"needs ~{preflight._gb(204 * GIB)} of GPU memory" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        run(alias, 128, monkeypatch)
    assert "at least 224 GB" in capsys.readouterr().err


def test_bonsai_alias_and_repo_are_refused_identically(monkeypatch):
    alias = "bonsai-27b-2bit"
    repo = "prism-ml/Ternary-Bonsai-27B-mlx-2bit"
    fits = []
    for name in (alias, repo):
        fits.append(
            preflight.catalog_memory_fit(
                name, ram_bytes=16 * GIB, recommended_working_set_bytes=None
            )
        )
        with pytest.raises(SystemExit) as exc:
            run(name, 16, monkeypatch)
        assert exc.value.code == 1
    assert fits[0] == fits[1]
    assert fits[0].fits is False
    assert fits[0].estimate_bytes == 13 * GIB
    assert fits[0].estimate_source == "curated_footprint"


def test_refuses_when_fitting_pick_fails(monkeypatch, capsys):
    with (
        patch("rapid_mlx.recommendations.fitting_picks", side_effect=RuntimeError),
        pytest.raises(SystemExit) as exc,
    ):
        run("qwen3.8-27b-4bit", 24, monkeypatch)
    assert exc.value.code == 1
    assert "rapid-mlx models" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("alias", "modality", "operations", "expected_pick"),
    [
        ("qwen-image-edit", "image-gen", {"image_to_image"}, None),
        (
            "qwen-image-2.1-bf16",
            "image-gen",
            {"text_to_image", "image_to_image"},
            None,
        ),
        (
            "diffusion-gemma-26b-8bit",
            "text-diffusion",
            set(),
            "diffusion-gemma-26b-4bit",
        ),
        ("gemma-4-31b-8bit", "text", set(), None),
    ],
)
def test_refusal_suggests_fitting_same_task_model(
    alias, modality, operations, expected_pick, monkeypatch, capsys
):
    from rapid_mlx.catalog.legacy import _main_capabilities

    monkeypatch.setattr("rapid_mlx.cli._cache_runnability", lambda _: False)
    monkeypatch.setattr("rapid_mlx.cli._recipe_free_disk_gb", lambda: 1000.0)
    monkeypatch.setattr(
        preflight, "_mlx_recommended_working_set_bytes", lambda: 25 * GIB
    )
    ram = 24 if alias == "qwen-image-2.1-bf16" else 32
    with pytest.raises(SystemExit) as exc:
        run(alias, ram, monkeypatch)
    assert exc.value.code == 1
    output = capsys.readouterr().err
    pick = output.split("rapid-mlx serve ", 1)[1].split()[0]
    profile = resolve_profile(pick)
    assert profile is not None
    assert profile.modality == modality
    assert operations.issubset(_main_capabilities(profile)["operation_modes"])
    if expected_pick is not None:
        assert pick == expected_pick
    run(pick, ram, monkeypatch)


@pytest.mark.parametrize(
    ("alias", "cached_repo", "free_gb", "expected_pick"),
    [
        (
            "qwen-image-edit",
            "mlx-community/Qwen-Image-2.1-mflux-q4",
            15.2,
            "qwen-image",
        ),
        ("qwen-image-edit", None, 15.2, "flux2-klein-4b"),
        ("qwen-image-edit", None, 1.0, "flux2-klein-4b"),
        ("qwen-image-edit", None, None, "flux2-klein-4b"),
        (
            "qwen-image-2.1-bf16",
            "bonsai-image-4b-2bit",
            100.0,
            "flux2-klein-4b",
        ),
        ("qwen-image-edit", "bonsai-image-4b-2bit", 100.0, "flux2-klein-4b"),
    ],
)
def test_same_task_pick_prefers_cache_disk_and_small_download(
    alias, cached_repo, free_gb, expected_pick, monkeypatch
):
    from rapid_mlx.cli import _DOWNLOAD_DISK_HEADROOM
    from rapid_mlx.model_sizes import size_bytes

    if cached_repo == "bonsai-image-4b-2bit":
        cached_repo = resolve_profile(cached_repo).hf_path
    monkeypatch.setattr(
        "rapid_mlx.cli._cache_runnability", lambda repo: repo == cached_repo
    )
    disk_probe = Mock(return_value=free_gb)
    monkeypatch.setattr("rapid_mlx.cli._recipe_free_disk_gb", disk_probe)
    pick, label = preflight._same_task_fitting_pick(
        alias, ram_bytes=32 * GIB, recommended_working_set_bytes=25 * GIB
    )
    if cached_repo == "mlx-community/Qwen-Image-2.1-mflux-q4":
        assert resolve_profile(pick).hf_path == cached_repo
        assert label == "image editing"
    else:
        assert pick == expected_pick
    if free_gb == 15.2 and cached_repo is None:
        assert (
            size_bytes(resolve_profile(pick).hf_path) * (1 + _DOWNLOAD_DISK_HEADROOM)
            <= 15.2e9
        )
    disk_probe.assert_called_once_with()


@pytest.mark.parametrize("recommended", [None, 25 * GIB])
def test_cached_fitting_text_model_wins(monkeypatch, recommended):
    repo = resolve_profile("gemma-4-26b-4bit").hf_path
    monkeypatch.setattr("rapid_mlx.cli._cache_runnability", lambda path: path == repo)
    disk_probe = Mock(return_value=14.9)
    monkeypatch.setattr("rapid_mlx.cli._recipe_free_disk_gb", disk_probe)
    assert preflight._same_task_fitting_pick(
        "gemma-4-31b-8bit",
        ram_bytes=32 * GIB,
        recommended_working_set_bytes=recommended,
    ) == ("gemma-4-26b-4bit", "text")
    disk_probe.assert_called_once_with()


@pytest.mark.parametrize("free_gb", [14.9, 1000.0, 0.25])
def test_text_pick_prefers_disk_then_recommendation_order(monkeypatch, free_gb):
    from rapid_mlx.catalog.legacy import _main_capabilities
    from rapid_mlx.cli import _DOWNLOAD_DISK_HEADROOM
    from rapid_mlx.model_sizes import size_bytes

    alias = "gemma-4-31b-8bit"
    monkeypatch.setattr("rapid_mlx.cli._cache_runnability", lambda _: False)
    disk_probe = Mock(return_value=free_gb)
    monkeypatch.setattr("rapid_mlx.cli._recipe_free_disk_gb", disk_probe)
    pick, label = preflight._same_task_fitting_pick(
        alias, ram_bytes=32 * GIB, recommended_working_set_bytes=25 * GIB
    )
    assert label == "text"
    if free_gb == 14.9:
        assert pick != "qwen3.8-27b-4bit"
        profile = resolve_profile(pick)
        assert size_bytes(profile.hf_path) * (1 + _DOWNLOAD_DISK_HEADROOM) <= 14.9e9
        assert "image_understanding" in _main_capabilities(profile)["operation_modes"]
    else:
        # Plentiful disk keeps today's pick. At 0.25 GB only sub-GB speculative
        # drafters would download; they are never suggested, so it falls back.
        assert pick == fitting_pick(32, 25, exclude=alias)
    disk_probe.assert_called_once_with()


@pytest.mark.parametrize("free_gb", [0.1, 1000.0, None])
def test_text_refusal_reports_download_disk_shortfall(monkeypatch, capsys, free_gb):
    from rapid_mlx.cli import _DOWNLOAD_DISK_HEADROOM
    from rapid_mlx.model_sizes import size_bytes

    monkeypatch.setattr("rapid_mlx.cli._cache_runnability", lambda _: False)
    monkeypatch.setattr("rapid_mlx.cli._recipe_free_disk_gb", lambda: free_gb)
    monkeypatch.setattr(
        preflight, "_mlx_recommended_working_set_bytes", lambda: 25 * GIB
    )
    with pytest.raises(SystemExit):
        run("gemma-4-31b-8bit", 32, monkeypatch)
    output = capsys.readouterr().err
    if free_gb == 0.1:
        pick = fitting_pick(32, 25, exclude="gemma-4-31b-8bit")
        required = size_bytes(resolve_profile(pick).hf_path) * (
            1 + _DOWNLOAD_DISK_HEADROOM
        )
        suggestion = f"  A model that fits this Mac: rapid-mlx serve {pick}"
        assert (
            suggestion
            + f"\n  It is not downloaded yet and needs ~{required / 1e9:.1f} "
            "GB of free disk; 0.1 GB is free."
        ) in output
    else:
        assert "It is not downloaded yet" not in output


@pytest.mark.parametrize("state", ["cached", "unknown-size", "probe-error", "image"])
def test_refusal_download_hint_uses_shared_disk_status(monkeypatch, capsys, state):
    pick = "flux2-klein-4b"
    repo = resolve_profile(pick).hf_path
    monkeypatch.setattr(
        preflight, "_same_task_fitting_pick", lambda *a, **kw: (pick, "image")
    )
    monkeypatch.setattr("rapid_mlx.cli._recipe_free_disk_gb", lambda: 0.5)
    monkeypatch.setattr(
        "rapid_mlx.cli._cache_runnability",
        lambda path: state == "cached" and path == repo,
    )
    if state == "unknown-size":
        from rapid_mlx.model_sizes import size_bytes

        monkeypatch.setattr(
            "rapid_mlx.model_sizes.size_bytes",
            lambda path: None if path == repo else size_bytes(path),
        )
    elif state == "probe-error":
        monkeypatch.setattr(
            "rapid_mlx.cli._recipe_free_disk_gb", Mock(side_effect=OSError)
        )
    with pytest.raises(SystemExit) as exc:
        run("qwen-image-edit", 32, monkeypatch)
    assert exc.value.code == 1
    output = capsys.readouterr().err
    assert ("It is not downloaded yet" in output) == (state == "image")


def test_text_pick_prefers_cached_over_undownloadable_full_match(monkeypatch):
    # Every vision candidate needs a download that does not fit 0.5 GB, so the
    # cached text-only model is suggested instead of an undownloadable match.
    repo = resolve_profile("qwen3.5-4b-4bit").hf_path
    monkeypatch.setattr("rapid_mlx.cli._cache_runnability", lambda path: path == repo)
    monkeypatch.setattr("rapid_mlx.cli._recipe_free_disk_gb", lambda: 0.5)
    assert preflight._same_task_fitting_pick(
        "gemma-4-31b-8bit",
        ram_bytes=32 * GIB,
        recommended_working_set_bytes=25 * GIB,
    ) == ("qwen3.5-4b-4bit", "text")


@pytest.mark.parametrize("missing", ["ram", "budget"])
def test_text_pick_without_memory_details(monkeypatch, missing):
    if missing == "budget":
        monkeypatch.setattr(preflight, "_working_set_budget", lambda *a: None)
    assert preflight._same_task_fitting_pick(
        "gemma-4-31b-8bit",
        ram_bytes=None if missing == "ram" else 32 * GIB,
        recommended_working_set_bytes=None,
    ) == (None, "text")


def test_same_task_pick_treats_cache_probe_fault_as_uncached(monkeypatch):
    def probe(repo):
        if repo == "mlx-community/Qwen-Image-2.1-mflux-q4":
            raise OSError("unreadable cache")
        return False

    monkeypatch.setattr("rapid_mlx.cli._cache_runnability", probe)
    monkeypatch.setattr("rapid_mlx.cli._recipe_free_disk_gb", lambda: 15.2)
    assert preflight._same_task_fitting_pick(
        "qwen-image-edit", ram_bytes=32 * GIB, recommended_working_set_bytes=25 * GIB
    ) == ("flux2-klein-4b", "image editing")


def test_text_diffusion_falls_back_to_text_pick():
    pick, label = preflight._same_task_fitting_pick(
        "diffusion-gemma-26b-8bit",
        ram_bytes=32 * GIB,
        recommended_working_set_bytes=12 * GIB,
    )
    assert (pick, label) == (
        fitting_pick(32, 12, exclude="diffusion-gemma-26b-8bit"),
        "text",
    )
    assert pick is not None
    assert resolve_profile(pick).modality == "text"


def test_same_task_pick_unknown_alias():
    assert preflight._same_task_fitting_pick(
        "not-a-catalog-model",
        ram_bytes=32 * GIB,
        recommended_working_set_bytes=25 * GIB,
    ) == (None, None)


def test_refusal_without_fitting_image_model(monkeypatch, capsys):
    monkeypatch.setattr(
        preflight, "_mlx_recommended_working_set_bytes", lambda: 3 * GIB
    )
    with pytest.raises(SystemExit) as exc:
        run("flux2-klein-4b", 4, monkeypatch)
    assert exc.value.code == 1
    output = capsys.readouterr().err
    assert "No image generation model in the catalog fits this Mac." in output
    assert "rapid-mlx serve " not in output
    assert "See every model and its size: rapid-mlx models" in output


def test_tier_picks_pass_at_floor(monkeypatch):
    for tier in load_recommendation_tiers():
        for pick in tier.picks:
            run(pick.alias, tier.floor_gb, monkeypatch)


@pytest.mark.parametrize("mode", ["disk_stream", "no_preflight", "cached"])
def test_bypasses(mode, monkeypatch):
    overrides = {}
    if mode == "cached":
        monkeypatch.setattr("rapid_mlx._download_gate.is_repo_cached", lambda _: True)
    else:
        overrides[mode] = True
    run("qwen3.8-27b-4bit", 24, monkeypatch, **overrides)


def test_pull_refuses_below_floor(monkeypatch, capsys, offline_preflight):
    # #6222: ``pull`` refuses below the published floor, before any download
    # is offered — a Mac that can never load the alias must not be asked to
    # fetch it first. At/above the floor the budget rule does not gate the
    # download (cached models skip it, so the load path still works).
    with pytest.raises(SystemExit) as exc:
        run("adaptive-harmonic-inkling-2-mini-4bit", 31, monkeypatch, command="pull")
    assert exc.value.code == 1
    from rapid_mlx.telemetry import server_start

    assert server_start.exit_reason_for(exc.value) == "memory_refused"
    output = capsys.readouterr().err
    assert "Nothing was downloaded" in output
    # The move-to-a-bigger-Mac escape hatch stays documented for pull.
    assert "To download anyway" in output
    assert "--no-preflight" in output
    # At the floor (32 GB) the same alias is admitted.
    run("adaptive-harmonic-inkling-2-mini-4bit", 32, monkeypatch, command="pull")


def test_pull_cached_still_bypasses(monkeypatch, offline_preflight):
    # A cached pull downloads nothing, so admission stays out of the way.
    monkeypatch.setattr("rapid_mlx._download_gate.is_repo_cached", lambda _: True)
    run("qwen3.8-27b-4bit", 24, monkeypatch, command="pull")


def _run_memory_fit(command, alias, ram, monkeypatch, **overrides):
    """Call the catalog admission check the way main() does for chat/run/bench."""
    profile = resolve_profile(alias)
    assert profile is not None
    monkeypatch.setattr(preflight, "physical_ram_bytes", lambda: ram * GIB)
    args = dict(
        command=command,
        model=profile.hf_path,
        _original_alias=alias,
        no_preflight=False,
        disk_stream=False,
    )
    args.update(overrides)
    preflight._check_catalog_memory_fit(SimpleNamespace(**args))


@pytest.mark.parametrize("command", ["chat", "run", "bench"])
def test_download_commands_refuse_before_the_consent_prompt(
    command, monkeypatch, capsys, offline_preflight
):
    # #6222: the download consent prompt must not offer a model this Mac
    # will refuse at load time. Below the published floor the admission
    # gate refuses before the consent prompt; the budget rule alone never
    # gates a first download (cached models skip it).
    with pytest.raises(SystemExit) as exc:
        _run_memory_fit(
            command, "adaptive-harmonic-inkling-2-mini-4bit", 31, monkeypatch
        )
    assert exc.value.code == 1
    output = capsys.readouterr().err
    assert "Nothing was downloaded" in output
    assert "--no-preflight" in output


@pytest.mark.parametrize("command", ["chat", "bench"])
def test_download_commands_pass_when_the_model_fits(
    command, monkeypatch, offline_preflight
):
    _run_memory_fit(command, "qwen3.5-4b-4bit", 16, monkeypatch)


@pytest.mark.parametrize("command", ["chat", "bench"])
def test_download_commands_no_preflight_bypasses(
    command, monkeypatch, offline_preflight
):
    _run_memory_fit(command, "qwen3.8-27b-4bit", 24, monkeypatch, no_preflight=True)


def test_omitted_model_skips_admission(monkeypatch, offline_preflight):
    # ``chat`` without an explicit model picks a locally-fitting one itself.
    monkeypatch.setattr(preflight, "physical_ram_bytes", lambda: 24 * GIB)
    preflight._check_catalog_memory_fit(
        SimpleNamespace(
            command="chat", model=None, no_preflight=False, disk_stream=False
        )
    )


def _floor_boundary(alias):
    """``(ram_below, ram_at)`` — whole GiB either side of the published floor.

    First-download entry points refuse below the floor and admit at it, so
    the admission limit the entry points enforce is the floor, not the
    working-set budget.
    """
    profile = resolve_profile(alias)
    assert profile is not None and profile.min_memory_gb is not None
    floor = int(profile.min_memory_gb)
    assert floor >= 2, "floor too small for a below/at pair"
    return floor - 1, floor


@pytest.mark.parametrize("command", ["pull", "chat", "run", "bench"])
def test_admission_around_the_limit_per_entry_point(
    command, monkeypatch, capsys, offline_preflight
):
    # #6222 review ask: a test per entry point with simulated memory just
    # below and just above the limit. Below the published floor → refused
    # before any download and before the consent prompt; at the floor →
    # admitted.
    alias = "adaptive-harmonic-inkling-2-mini-4bit"
    ram_below, ram_at = _floor_boundary(alias)

    def invoke(ram_gb):
        monkeypatch.setattr(preflight, "physical_ram_bytes", lambda: ram_gb * GIB)
        if command == "pull":
            run(alias, ram_gb, monkeypatch, command="pull")
        else:
            _run_memory_fit(command, alias, ram_gb, monkeypatch)

    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        invoke(ram_below)
    assert exc.value.code == 1
    from rapid_mlx.telemetry import server_start

    assert server_start.exit_reason_for(exc.value) == "memory_refused"
    captured = capsys.readouterr()
    assert "Nothing was downloaded" in captured.err
    # The consent prompt ("About to download …") must never appear: admission
    # runs before the download gate for every one of these entry points.
    assert "About to download" not in captured.out + captured.err

    invoke(ram_at)  # must not raise


@pytest.mark.parametrize("command", ["pull", "chat", "run", "bench"])
def test_at_floor_over_budget_admitted_per_entry_point(
    command, monkeypatch, capsys, offline_preflight
):
    # #6222 review (raullenchai): RAM at the published floor with only the
    # GPU-budget rule failing must be admitted by the first-download entry
    # points — a cached model skips the budget rule, so refusing the
    # download would remove the only path that works today on such Macs.
    # A tight MLX working set makes the budget rule fail at the floor.
    monkeypatch.setattr(
        preflight, "_mlx_recommended_working_set_bytes", lambda: 1 * GIB
    )
    alias = "adaptive-harmonic-inkling-2-mini-4bit"
    _ram_below, ram_at = _floor_boundary(alias)
    # Sanity: the refusal the gate sees really is the budget rule, not floor.
    refusal = preflight.catalog_memory_refusal(
        alias,
        ram_bytes=ram_at * GIB,
        recommended_working_set_bytes=1 * GIB,
        cached=False,
    )
    assert refusal is not None and refusal.kind == "gpu_budget"

    if command == "pull":
        run(alias, ram_at, monkeypatch, command="pull")
    else:
        _run_memory_fit(command, alias, ram_at, monkeypatch)


def test_at_floor_over_budget_still_refuses_serve(
    monkeypatch, capsys, offline_preflight
):
    # ``serve`` keeps the full admission decision, GPU-budget rule included:
    # the same at-floor/over-budget setup still refuses an uncached serve.
    monkeypatch.setattr(
        preflight, "_mlx_recommended_working_set_bytes", lambda: 1 * GIB
    )
    with pytest.raises(SystemExit) as exc:
        run("adaptive-harmonic-inkling-2-mini-4bit", 32, monkeypatch)
    assert exc.value.code == 1
    assert "Nothing was downloaded" in capsys.readouterr().err


@pytest.mark.parametrize(
    "command, expected",
    [
        ("serve", "serve_failed"),
        ("pull", "pull_failed"),
        ("chat", None),
        ("run", None),
        ("bench", None),
    ],
)
def test_emit_rejection_classifies_by_command(command, expected, monkeypatch):
    # #6222 review: chat/run/bench rejections used to be recorded as pull
    # failures. Only ``pull`` is a pull and only ``serve`` is a serve; the
    # other entry points emit no lifecycle failure event.
    # The module's ``offline_preflight`` fixture mocks ``_emit_rejection``
    # itself; exercise the real function captured at import time instead.
    from rapid_mlx.telemetry import model_events

    calls = []
    monkeypatch.setattr(
        model_events,
        "emit_model_pull_failed",
        lambda *args, **kwargs: calls.append(("pull_failed", args, kwargs)),
    )
    monkeypatch.setattr(
        model_events,
        "emit_model_serve_failed",
        lambda *args, **kwargs: calls.append(("serve_failed", args, kwargs)),
    )
    _REAL_EMIT_REJECTION(
        SimpleNamespace(command=command, model="some-alias"),
        preflight.PreflightRejectedError(preflight.INSUFFICIENT_MEMORY),
    )
    assert [kind for kind, *_ in calls] == ([] if expected is None else [expected])


def test_metal_budget(monkeypatch):
    monkeypatch.setattr(
        preflight, "_mlx_recommended_working_set_bytes", lambda: 20 * GIB
    )
    assert preflight.metal_working_set_bytes(16 * GIB) == 16 * GIB
    assert preflight.metal_working_set_bytes(64 * GIB) == 20 * GIB
    monkeypatch.setattr(preflight, "_mlx_recommended_working_set_bytes", lambda: None)
    assert preflight.metal_working_set_bytes(16 * GIB) == int(16 * GIB * 2 / 3)
    assert preflight.metal_working_set_bytes(64 * GIB) == 48 * GIB
    assert preflight.metal_working_set_bytes(None) is None


@pytest.mark.parametrize("value, expected", [(123, 123), (0, None), (None, None)])
def test_real_mlx_working_set_probe(monkeypatch, value, expected):
    fake_pkg = ModuleType("mlx")
    fake_core = ModuleType("mlx.core")

    def device_info():
        if value is None:
            raise RuntimeError("device unavailable")
        return {"max_recommended_working_set_size": value}

    fake_core.device_info = device_info
    fake_pkg.core = fake_core
    monkeypatch.setitem(sys.modules, "mlx", fake_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)
    assert _REAL_PROBE() == expected


def test_catalog_check_passes_when_ram_unknown(monkeypatch):
    monkeypatch.setattr(preflight, "physical_ram_bytes", lambda: None)
    args = SimpleNamespace(command="serve", model="qwen3.8-27b-4bit")
    preflight._check_catalog_memory_fit(args)


def test_met_floor_passes_when_weights_unknown(monkeypatch):
    monkeypatch.setattr("rapid_mlx.model_sizes.size_bytes", lambda _: None)
    monkeypatch.setattr(
        preflight, "_mlx_recommended_working_set_bytes", lambda: 12 * GIB
    )
    run("qwen3-coder-30b-4bit", 24, monkeypatch)


def test_unmeasured_model_passes_when_weights_unknown(monkeypatch):
    monkeypatch.setattr("rapid_mlx.model_sizes.size_bytes", lambda _: None)
    run("qwen3.8-27b-mixed-3.5bpw", 24, monkeypatch)


def test_catalog_check_swallows_resolver_exception(monkeypatch, capsys):
    args = SimpleNamespace(command="serve", model="qwen3.8-27b-4bit")

    def fail(_):
        raise RuntimeError("resolution failed")

    monkeypatch.setattr("rapid_mlx.model_aliases.resolve_profile", fail)
    preflight._check_catalog_memory_fit(args)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("recommended", [20 * GIB, None])
def test_met_floor_passes_with_sufficient_or_unknown_metal_limit(
    monkeypatch, recommended
):
    probe = patch.object(
        preflight, "_mlx_recommended_working_set_bytes", return_value=recommended
    )
    with probe as mock_probe:
        run("qwen3-coder-30b-4bit", 24, monkeypatch)
    mock_probe.assert_called_once()


def test_met_floor_refuses_weights_above_metal_limit(monkeypatch, capsys):
    from rapid_mlx.model_sizes import size_bytes

    alias = "qwen3-coder-30b-4bit"
    profile = resolve_profile(alias)
    assert profile is not None
    weights = size_bytes(profile.hf_path)
    assert weights is not None and weights > 12 * GIB
    with (
        patch.object(
            preflight, "_mlx_recommended_working_set_bytes", return_value=12 * GIB
        ) as probe,
        pytest.raises(SystemExit),
    ):
        run(alias, 24, monkeypatch)
    probe.assert_called_once()
    assert f"needs ~{preflight._gb(weights)} of GPU memory" in capsys.readouterr().err


def test_fitting_pick():
    tier = next(t for t in load_recommendation_tiers() if t.floor_gb == 16)
    assert fitting_pick(16, 100) == tier.picks[0].alias
    assert (
        fitting_pick(16, 100, exclude=tier.picks[0].alias.upper())
        == tier.picks[1].alias
    )
    assert fitting_pick(16, 0) is None


def test_fitting_pick_searches_lower_tiers():
    tiers = load_recommendation_tiers()
    lower, current = tiers[1], tiers[2]
    budget = 3.0
    assert all(pick.footprint_gb > budget for pick in current.picks)
    expected = next(pick.alias for pick in lower.picks if pick.footprint_gb <= budget)
    assert fitting_pick(current.floor_gb, budget) == expected
    assert (
        fitting_pick(current.floor_gb, budget, exclude=expected.upper())
        == tiers[0].picks[0].alias
    )


def test_cli_piped_alias_precedes_memory_refusal():
    import os
    import subprocess

    code = """
import sys
from rapid_mlx.byom import preflight
import rapid_mlx._download_gate as gate
preflight.physical_ram_bytes = lambda: 16 << 30
preflight._mlx_recommended_working_set_bytes = lambda: 11 << 30
gate.is_repo_cached = lambda _: False
sys.argv = ['rapid-mlx', 'serve', 'gemma-4-31b-8bit']
from rapid_mlx.cli import main
main()
"""
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    result = subprocess.run(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        text=True,
        timeout=60,
    )
    assert result.returncode == 1, result.stdout
    assert result.stdout.index("Alias:") < result.stdout.index("needs ~")


def test_met_floor_refuses_when_recommendation_lookup_fails(monkeypatch, capsys):
    with (
        patch.object(
            preflight, "_mlx_recommended_working_set_bytes", return_value=12 * GIB
        ),
        patch(
            "rapid_mlx.recommendations.recommendation_footprint_gb",
            side_effect=RuntimeError,
        ),
        pytest.raises(SystemExit),
    ):
        run("qwen3-coder-30b-4bit", 24, monkeypatch)
    assert "Nothing was downloaded" in capsys.readouterr().err


def test_catalog_fit_uses_measured_footprint_when_weights_lookup_fails():
    with (
        patch("rapid_mlx.model_sizes.size_bytes", side_effect=RuntimeError),
        patch("rapid_mlx.recommendations.recommendation_footprint_gb", return_value=20),
    ):
        result = preflight.catalog_memory_fit(
            "qwen3-coder-30b-4bit",
            ram_bytes=8 * GIB,
            recommended_working_set_bytes=6 * GIB,
        )
    assert result.fits is False
    assert result.fit_basis == "gpu_budget"
    assert result.estimate_source == "curated_footprint"


def test_image_fit_uses_admission_charge():
    result = preflight.catalog_memory_fit(
        "flux-schnell", ram_bytes=32 * GIB, recommended_working_set_bytes=24 * GIB
    )
    assert result.estimate_bytes == int(21.4 * GIB)
    assert result.estimate_source == "measured_peak"


@pytest.mark.parametrize("alias", ["qwen-image", "qwen-image-2.1"])
def test_image_fit_uses_admission_charge_instead_of_weights(alias):
    kwargs = dict(ram_bytes=16 * GIB, recommended_working_set_bytes=int(10.67 * GIB))
    result = preflight.catalog_memory_fit(alias, **kwargs)
    assert result.fits is True
    assert result.estimate_bytes == 6 * GIB
    assert result.estimate_source == "measured_peak"
    assert preflight.catalog_memory_refusal(alias, cached=False, **kwargs) is None


@pytest.mark.parametrize("alias", ["flux2-klein-4b", "z-image-turbo"])
@pytest.mark.parametrize("recommended", [None, int(10.67 * GIB), 12 * GIB])
@pytest.mark.parametrize("cached", [False, True])
def test_16gb_image_models_pass_at_documented_minimum(
    alias, recommended, cached, monkeypatch
):
    kwargs = dict(ram_bytes=16 * GIB, recommended_working_set_bytes=recommended)
    for name in (alias, resolve_profile(alias).hf_path):
        fit = preflight.catalog_memory_fit(name, **kwargs)
        assert fit.floor_gib == 16
        assert fit.fits is True
        assert preflight.catalog_memory_refusal(name, cached=cached, **kwargs) is None
    monkeypatch.setattr("rapid_mlx.cli._cache_runnability", lambda _: cached)
    monkeypatch.setattr(
        preflight, "_mlx_recommended_working_set_bytes", lambda: recommended
    )
    run(alias, 16, monkeypatch)


@pytest.mark.parametrize("recommended", [None, int(10.67 * GIB), 12 * GIB])
def test_flux3_klein_still_refused_on_16gb(recommended, monkeypatch, capsys):
    monkeypatch.setattr("rapid_mlx.cli._cache_runnability", lambda _: False)
    monkeypatch.setattr(
        preflight, "_mlx_recommended_working_set_bytes", lambda: recommended
    )
    with pytest.raises(SystemExit):
        run("flux3-klein", 16, monkeypatch)
    assert "at least 24 GB" in capsys.readouterr().err


@pytest.mark.parametrize("recommended", [None])
def test_catalog_documented_minimum_guarantees_admission(recommended):
    from rapid_mlx.cli import _available_models_json_payload
    from rapid_mlx.model_aliases import list_profiles

    # The public catalog and serve must consume the same profile field.
    payload = _available_models_json_payload()
    published = {
        row["alias"]: row["min_memory_gb"]
        for rows in payload.values()
        if isinstance(rows, list)
        for row in rows
        if isinstance(row, dict) and "alias" in row and "min_memory_gb" in row
    }
    assert published
    # Swift consumes this same fixture through ModelCatalog's production JSON
    # parser and checks capacity plus the real resident ceiling. Pin every image
    # floor to the live public catalog here, so either language drifting fails.
    desktop_rows = json.loads(
        (Path(__file__).parent / "fixtures/catalog_image_memory.json").read_text()
    )["image"]
    assert desktop_rows == [
        {key: row[key] for key in ("alias", "min_memory_gb", "default_steps")}
        for row in payload["image"]
        if row.get("min_memory_gb") is not None
    ]
    for row in desktop_rows:
        floor = row["min_memory_gb"]
        for ram in (floor - 1, floor, floor * 2):
            fit = preflight.catalog_memory_fit(
                row["alias"],
                ram_bytes=int(ram * GIB),
                recommended_working_set_bytes=recommended,
            )
            assert fit.fits is (ram >= floor), row["alias"]
    for alias, profile in list_profiles().items():
        floor = profile.min_memory_gb
        if floor is None:
            continue
        assert published[alias] == floor
        for ram in (floor, floor * 2):
            kwargs = dict(
                ram_bytes=int(ram * GIB),
                recommended_working_set_bytes=recommended,
            )
            fit = preflight.catalog_memory_fit(alias, **kwargs)
            assert fit.fits is True, alias
            assert fit.floor_gib == floor, alias
            for cached in (False, True):
                assert (
                    preflight.catalog_memory_refusal(alias, cached=cached, **kwargs)
                    is None
                ), alias


def test_qwen_4b_on_8gb_uses_runtime_footprint():
    kwargs = dict(ram_bytes=8 * GIB, recommended_working_set_bytes=None)
    fit = preflight.catalog_memory_fit("qwen3.5-4b-4bit", **kwargs)
    assert fit.floor_gib == resolve_profile("qwen3.5-4b-4bit").min_memory_gb == 16
    assert fit.estimate_bytes == 6 * GIB
    assert fit.estimate_source == "curated_footprint"
    assert fit.budget_bytes == int(8 * GIB * 2 / 3)
    assert fit.fits is False
    refusal = preflight.catalog_memory_refusal(
        "qwen3.5-4b-4bit", cached=False, **kwargs
    )
    assert refusal.kind == "gpu_budget"
    assert refusal.footprint_bytes == 6 * GIB


@pytest.mark.parametrize(
    "alias, ram, modality",
    [("flux2-klein-4b", 8, "image-gen"), ("qwen3.5-4b-4bit", 8, "text")],
)
def test_small_mac_refusal_explains_runtime_and_offers_fitting_alternative(
    alias, ram, modality, monkeypatch, capsys
):
    monkeypatch.setattr("rapid_mlx.cli._cache_runnability", lambda _: False)
    monkeypatch.setattr("rapid_mlx.cli._recipe_free_disk_gb", lambda: 1000.0)
    budget = int(ram * GIB * 2 / 3)
    monkeypatch.setattr(preflight, "_mlx_recommended_working_set_bytes", lambda: budget)
    with pytest.raises(SystemExit):
        run(alias, ram, monkeypatch)
    output = capsys.readouterr().err
    assert ("text encoder, VAE" in output) == (modality == "image-gen")
    assert "Nothing was downloaded" in output
    marker = "A model that fits this Mac: rapid-mlx serve "
    if modality == "image-gen" and marker not in output:
        return  # no shipped image model fits an 8 GB Mac's GPU budget
    pick = output.split(marker)[1].split()[0]
    assert pick != alias
    assert resolve_profile(pick).modality == modality
    assert (
        preflight.catalog_memory_fit(
            pick, ram_bytes=ram * GIB, recommended_working_set_bytes=budget
        ).fits
        is True
    )


def test_image_bf16_uses_admission_charge():
    result = preflight.catalog_memory_fit(
        "qwen-image-2.1-bf16", ram_bytes=64 * GIB, recommended_working_set_bytes=None
    )
    assert result.estimate_bytes == 28 * GIB
    assert result.estimate_source == "measured_peak"


def test_image_at_floor_refuses_when_weights_exceed_gpu_budget(monkeypatch):
    alias = "flux-schnell"
    weights = 20 * GIB
    monkeypatch.setattr("rapid_mlx.model_sizes.size_bytes", lambda _: weights)
    result = preflight.catalog_memory_fit(
        alias, ram_bytes=32 * GIB, recommended_working_set_bytes=8 * GIB
    )
    assert (result.fits, result.fit_basis) == (False, "memory_floor")
    refusal = preflight.catalog_memory_refusal(
        alias, ram_bytes=32 * GIB, recommended_working_set_bytes=8 * GIB, cached=False
    )
    assert refusal.kind == "gpu_budget"
    assert refusal.footprint_bytes == result.estimate_bytes


def test_image_at_floor_passes_when_admission_charge_exceeds_gpu_budget(monkeypatch):
    alias = "flux-schnell"
    estimate = 20 * GIB
    monkeypatch.setattr("rapid_mlx.model_sizes.size_bytes", lambda _: 4 * GIB)
    monkeypatch.setattr(
        "rapid_mlx.runtime.resident_models.measured_image_estimate_bytes",
        lambda _: estimate,
    )
    monkeypatch.setattr(
        "rapid_mlx.recommendations.recommendation_footprint_gb", lambda _: None
    )
    result = preflight.catalog_memory_fit(
        alias, ram_bytes=32 * GIB, recommended_working_set_bytes=12 * GIB
    )
    assert result.estimate_bytes == estimate
    assert result.fits is True
    refusal = preflight.catalog_memory_refusal(
        alias, ram_bytes=32 * GIB, recommended_working_set_bytes=12 * GIB, cached=False
    )
    assert refusal is None


def test_image_below_floor_refusal():
    refusal = preflight.catalog_memory_refusal(
        "qwen-image-edit",
        ram_bytes=32 * GIB,
        recommended_working_set_bytes=24 * GIB,
        cached=False,
    )
    assert refusal.kind == "memory_floor"


@pytest.mark.parametrize(
    "estimate_bytes, budget_bytes",
    [(20 * GIB, None), (None, 12 * GIB)],
    ids=["missing-budget", "missing-footprint"],
)
def test_catalog_refusal_passes_when_gpu_fit_details_missing(
    estimate_bytes, budget_bytes
):
    result = preflight.CatalogMemoryFit(
        estimate_bytes=estimate_bytes,
        estimate_source="unknown",
        budget_bytes=budget_bytes,
        ram_bytes=16 * GIB,
        fits=False,
        fit_basis="gpu_budget",
        floor_gib=None,
    )
    with patch.object(preflight, "catalog_memory_fit", return_value=result) as fit:
        refusal = preflight.catalog_memory_refusal(
            "qwen3.8-27b-4bit",
            ram_bytes=16 * GIB,
            recommended_working_set_bytes=12 * GIB,
            cached=False,
        )
    assert refusal is None
    fit.assert_called_once_with(
        "qwen3.8-27b-4bit",
        ram_bytes=16 * GIB,
        recommended_working_set_bytes=12 * GIB,
    )


def test_catalog_refusal_swallows_fit_exception():
    with patch.object(
        preflight, "catalog_memory_fit", side_effect=RuntimeError("fit failed")
    ) as fit:
        refusal = preflight.catalog_memory_refusal(
            "qwen3.8-27b-4bit",
            ram_bytes=16 * GIB,
            recommended_working_set_bytes=12 * GIB,
            cached=False,
        )
    assert refusal is None
    fit.assert_called_once_with(
        "qwen3.8-27b-4bit",
        ram_bytes=16 * GIB,
        recommended_working_set_bytes=12 * GIB,
    )


@pytest.mark.parametrize("alias", ["diffusion-gemma-26b-8bit", "qwen-image-edit"])
def test_non_text_refuses_before_download(alias, monkeypatch, capsys):
    monkeypatch.setattr(
        preflight, "_mlx_recommended_working_set_bytes", lambda: 24 * GIB
    )
    with pytest.raises(SystemExit):
        run(alias, 32, monkeypatch)
    output = capsys.readouterr().err
    assert "Nothing was downloaded" in output
    assert "proceeding anyway" not in output


def test_cached_mflux_snapshot_keeps_floor_warning(tmp_path, monkeypatch):
    import huggingface_hub.file_download as file_download

    from rapid_mlx._download_gate import IMAGE_MODEL_REVISIONS

    profile = resolve_profile("qwen-image-edit")
    repo = profile.hf_path
    repo_root = tmp_path / f"models--{repo.replace('/', '--')}"
    revision = IMAGE_MODEL_REVISIONS[repo]
    snap = repo_root / "snapshots" / revision
    (snap / "tokenizer").mkdir(parents=True)
    (snap / "tokenizer" / "tokenizer.json").write_text("{}")
    for component in ("transformer", "text_encoder", "vae"):
        directory = snap / component
        directory.mkdir()
        (directory / "model.safetensors.index.json").write_text(
            '{"weight_map": {"a": "0.safetensors", "b": "1.safetensors"}}'
        )
        for shard in ("0.safetensors", "1.safetensors"):
            (directory / shard).write_bytes(b"weights")
    (repo_root / "refs").mkdir()
    (repo_root / "refs" / "main").write_text(revision)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(file_download, "HF_HUB_CACHE", str(tmp_path), raising=False)
    monkeypatch.setattr(preflight, "physical_ram_bytes", lambda: 64 * GIB)
    monkeypatch.setattr(
        preflight, "mlx_recommended_working_set_bytes", lambda: 48 * GIB
    )
    preflight._check_catalog_memory_fit(
        SimpleNamespace(command="serve", model="qwen-image-edit")
    )


def test_cached_image_keeps_floor_warning(monkeypatch, capsys):
    from rapid_mlx.cli import _check_alias_min_memory

    monkeypatch.setattr("rapid_mlx.cli._cache_runnability", lambda _: True)
    monkeypatch.setattr(
        "psutil.virtual_memory", lambda: SimpleNamespace(total=32 * GIB)
    )
    run("qwen-image-edit", 32, monkeypatch)
    _check_alias_min_memory("qwen-image-edit")
    assert "proceeding anyway" in capsys.readouterr().out


def test_cached_alias_below_enforced_floor_exits(monkeypatch):
    monkeypatch.setattr("rapid_mlx._download_gate.is_repo_cached", lambda _: True)
    monkeypatch.setattr(preflight, "physical_ram_bytes", lambda: 36 * GIB)
    args = SimpleNamespace(command="serve", model="qwen3.8-27b-tensorfold")
    with pytest.raises(SystemExit):
        preflight._check_catalog_memory_fit(args)


@pytest.mark.parametrize("ram, fits", [(36, False), (48, True), (64, True)])
def test_catalog_fit_enforced_floor(ram, fits):
    result = preflight.catalog_memory_fit(
        "qwen3.8-27b-tensorfold",
        ram_bytes=ram * GIB,
        recommended_working_set_bytes=None,
    )
    assert (result.fits, result.fit_basis) == (fits, "memory_floor")


@pytest.mark.parametrize("raises", [False, True])
def test_catalog_fit_unknown_profile(monkeypatch, raises):
    if raises:

        def fail(_alias):
            raise RuntimeError("profile lookup failed")

        monkeypatch.setattr("rapid_mlx.model_aliases.resolve_profile", fail)

    result = preflight.catalog_memory_fit(
        "unknown-alias", ram_bytes=8 * GIB, recommended_working_set_bytes=6 * GIB
    )
    assert result.estimate_bytes is None
    assert result.fits is None
    assert result.fit_basis == "unknown"


def test_offline_guard_records_swallowed_lookup(offline_preflight):
    from huggingface_hub import model_info

    try:
        model_info("example", revision="main")
    except Exception:
        pass
    assert offline_preflight.network_calls == [
        ("model_info", ("example",), {"revision": "main"})
    ]
    offline_preflight.network_calls.clear()
