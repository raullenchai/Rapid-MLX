from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

from rapid_mlx import _download_gate, _mirror, cli, model_downloads
from rapid_mlx.byom import preflight
from rapid_mlx.model_aliases import resolve_profile
from rapid_mlx.model_sizes import size_bytes
from rapid_mlx.models.deepseek_v41_native import artifacts_1214 as product

ALIAS = product.FLASH_1214_ALIAS
ADMITTED_ENV = "RAPID_MLX_FLASH_1214_ADMITTED_BYTES"
REPO = product.FLASH_1214.target.repo
TOTAL = product.FLASH_1214.total_bytes
GIB = 1 << 30
REAL_SERVE = cli.serve_command
pytestmark = pytest.mark.catalog_memory_preflight


def unexpected(*args, **kwargs):
    pytest.fail("entered the generic model path")


@pytest.fixture
def host(monkeypatch):
    monkeypatch.setattr(model_downloads, "_cli_disabled", False)
    for flag in (
        "RAPID_MLX_AUTO_PULL",
        "RAPID_MLX_DISABLE_MODEL_DOWNLOADS",
        "RAPID_MLX_CHAT_SPAWN",
        "RAPID_MLX_FLASH_1214_ADMITTED_BYTES",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
    ):
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setenv("RAPID_MLX_DISABLE_VERSION_CHECK", "1")
    monkeypatch.setattr(cli, "_flash_1214_admitted_bytes", None)
    # Registered through setenv so teardown removes what the gate writes.
    monkeypatch.setenv(ADMITTED_ENV, "")
    monkeypatch.delenv(ADMITTED_ENV)
    monkeypatch.setattr(preflight, "physical_ram_bytes", lambda: 256 * GIB)
    monkeypatch.setattr(preflight, "mlx_recommended_working_set_bytes", lambda: None)
    monkeypatch.setattr(
        preflight, "_same_task_fitting_pick", lambda *a, **k: (None, None)
    )
    monkeypatch.setattr(_mirror, "_cache_disk_space", lambda: ("cache", TOTAL * 2))
    monkeypatch.setattr(_download_gate, "require_repo_cache_probe", unexpected)
    monkeypatch.setattr(_download_gate, "estimate_download_size_bytes", unexpected)
    monkeypatch.setattr(cli, "_offline_complete_cached_snapshot", unexpected)
    monkeypatch.setattr(cli, "_cache_runnability", unexpected)
    monkeypatch.setattr(cli, "_pull_repository", unexpected)
    monkeypatch.setattr(preflight, "inspect_hub", unexpected)
    paths = object()
    resolved = []

    def resolve(max_download_bytes=None):
        resolved.append(paths)
        return paths

    def run(command, missing, *options):
        monkeypatch.setattr(
            product,
            "flash_1214_cache_status",
            lambda: product.Flash1214CacheStatus(TOTAL, missing),
        )
        monkeypatch.setattr(sys, "argv", ["rapid-mlx", command, ALIAS, *options])
        cli.main()

    def serve(args):
        assert args.model == REPO and args._original_alias == ALIAS
        assert cli._prefetch_flash_1214(force_disk_check=False) is paths

    monkeypatch.setattr(product, "resolve_flash_1214_paths", resolve)
    monkeypatch.setattr(cli, "serve_command", serve)
    return run, resolved


def test_alias_pins_text_runtime_and_size():
    profile = resolve_profile(ALIAS)
    assert profile.hf_path == REPO
    assert profile.revision == product.FLASH_1214.target.revision
    assert profile.min_memory_gb == product.FLASH_1214_MIN_MEMORY_GB == 192
    assert profile.resident_memory_gb == 165
    assert profile.enforce_min_memory and profile.experimental
    assert profile.reasoning_parser == "deepseek_v41"
    assert profile.tool_call_parser == "deepseek_v41"
    assert size_bytes(REPO) == TOTAL
    assert _download_gate.estimate_download_size_bytes(REPO) == TOTAL


@pytest.mark.parametrize("missing", [0, TOTAL, product.FLASH_1214.draft.files[0].size])
def test_serve_consent_uses_only_missing_bytes(host, monkeypatch, capsys, missing):
    run, resolved = host
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or "y")
    if not missing:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.setattr(_mirror, "_cache_disk_space", unexpected)
    run("serve", missing)
    assert len(resolved) == 1
    output = capsys.readouterr().out
    if missing:
        assert len(prompts) == 1
        assert f"About to download {ALIAS}" in output
        assert f"Estimated size: {_download_gate._format_size(missing)}" in output
    else:
        assert not prompts and "About to download" not in output


@pytest.mark.parametrize(
    ("flag", "message"),
    [
        ("TRANSFORMERS_OFFLINE", "offline mode"),
        ("RAPID_MLX_DISABLE_MODEL_DOWNLOADS", "downloads are disabled"),
    ],
)
def test_missing_cache_refuses_even_noninteractive(
    host, monkeypatch, capsys, flag, message
):
    run, resolved = host
    monkeypatch.setenv(flag, "1")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(_download_gate, "confirm_or_abort", unexpected)
    with pytest.raises(SystemExit) as exc:
        run("serve", TOTAL)
    assert exc.value.code == 1 and not resolved
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("command", ["serve", "pull"])
def test_disk_refusal_checks_partial_size_with_headroom(
    host, monkeypatch, capsys, command
):
    run, resolved = host
    missing = 50 * 10**9
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(_mirror, "_cache_disk_space", lambda: ("cache", missing))
    with pytest.raises(SystemExit) as exc:
        run(command, missing)
    assert exc.value.code == 1 and not resolved
    output = capsys.readouterr().err
    assert "Insufficient disk space" in output and "50.0 GB" in output
    assert "10% working space" in output


@pytest.mark.parametrize(
    ("ram", "recommended", "expected"),
    [
        (191, None, "at least 192 GB"),
        (256, 160 * GIB, "needs ~165 GB of GPU memory"),
    ],
)
def test_memory_refusal_precedes_consent(
    host, monkeypatch, capsys, ram, recommended, expected
):
    run, resolved = host
    monkeypatch.setattr(preflight, "physical_ram_bytes", lambda: ram * GIB)
    monkeypatch.setattr(
        preflight, "mlx_recommended_working_set_bytes", lambda: recommended
    )
    monkeypatch.setattr(_download_gate, "confirm_or_abort", unexpected)
    with pytest.raises(SystemExit) as exc:
        run("serve", TOTAL)
    assert exc.value.code == 1 and not resolved
    assert expected in capsys.readouterr().err


def test_pull_prewarms_the_product_selection(host, monkeypatch):
    run, resolved = host
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    run("pull", TOTAL)
    assert len(resolved) == 1


@pytest.mark.parametrize("disable_tools", [False, True])
def test_serve_checks_listener_before_resolving_and_hands_paths_to_server(
    host, monkeypatch, disable_tools
):
    from fastapi import FastAPI

    from rapid_mlx import _version_check
    from rapid_mlx.models import deepseek_v41_native

    run, resolved = host
    order = []
    server = SimpleNamespace(
        app=FastAPI(),
        _max_request_bytes=8 * 1024**2,
        _body_receive_timeout_seconds=15.0,
        load_model=unexpected,
        configure_logging=lambda level: "warning",
        _resolve_api_key=lambda value: value,
        configure_cors_from_env=lambda origins: [],
        configure_trusted_hosts=lambda hosts: None,
        get_resolved_cors_policy=lambda: None,
        _sync_config=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "rapid_mlx.server", server)
    monkeypatch.setattr("rapid_mlx.server", server, raising=False)
    monkeypatch.setitem(
        sys.modules, "rapid_mlx.scheduler", SimpleNamespace(SchedulerConfig=object)
    )
    native_server = SimpleNamespace(run_server=lambda **kw: order.append(kw))
    monkeypatch.setitem(
        sys.modules, f"{deepseek_v41_native.__name__}.server", native_server
    )
    monkeypatch.setattr(_version_check, "prompt_upgrade_if_available", lambda: False)
    monkeypatch.setattr(cli, "_check_alias_min_memory", lambda alias: None)
    monkeypatch.setattr(cli, "_ensure_model_downloaded", unexpected)
    monkeypatch.setattr(
        cli, "_resolve_serve_port", lambda *a, **kw: order.append("listener") or 8000
    )
    monkeypatch.setattr(
        _mirror,
        "_cache_disk_space",
        lambda: (order.append("disk") or "cache", TOTAL * 2),
    )
    monkeypatch.setattr(cli, "serve_command", REAL_SERVE)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    run("serve", TOTAL, *(("--no-tool-call-parser",) if disable_tools else ()))
    assert order[:2] == ["listener", "disk"]
    assert len(resolved) == 1
    assert order[2]["flash_1214_paths"] is resolved[0]
    assert order[2]["served_model_name"] == ALIAS
    assert order[2]["reasoning_parser_name"] == "deepseek_v41"
    assert order[2]["tool_call_parser"] == (None if disable_tools else "deepseek_v41")


def test_implicit_download_entry_points_use_the_product_selection(host, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_check_alias_min_memory", lambda *_a, **_k: None)
    monkeypatch.setattr(
        cli, "_prefetch_flash_1214", lambda *, force_disk_check: seen.append(1)
    )
    cli._ensure_target_model_downloaded(ALIAS)
    assert seen == [1]


def _files_vanish_after_gate(monkeypatch, shown):
    """``shown`` bytes are missing until the gate admits them; then all are."""
    gone = []
    admit = cli._admit_flash_1214_download

    def admit_then_vanish(missing):
        admit(missing)
        gone.append(1)

    monkeypatch.setattr(cli, "_admit_flash_1214_download", admit_then_vanish)
    monkeypatch.setattr(
        product,
        "flash_1214_cache_status",
        lambda: product.Flash1214CacheStatus(TOTAL, TOTAL if gone else shown),
    )


@pytest.mark.parametrize("shown", [0, product.FLASH_1214.draft.files[0].size])
def test_download_never_exceeds_the_amount_shown_at_the_gate(
    host, monkeypatch, capsys, shown
):
    _, resolved = host
    monkeypatch.setenv("RAPID_MLX_AUTO_PULL", "1")
    _files_vanish_after_gate(monkeypatch, shown)
    monkeypatch.setattr(sys, "argv", ["rapid-mlx", "serve", ALIAS])
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 1 and not resolved
    error = capsys.readouterr().err
    assert _download_gate._format_size(TOTAL) in error
    assert "run the command again" in error


def test_prefetch_admits_nothing_more_once_files_are_in_place(host, monkeypatch):
    run, resolved = host
    monkeypatch.setenv("RAPID_MLX_AUTO_PULL", "1")
    run("serve", TOTAL)
    assert len(resolved) == 1 and cli._flash_1214_admitted_bytes == 0
    monkeypatch.setattr(
        product,
        "flash_1214_cache_status",
        lambda: product.Flash1214CacheStatus(TOTAL, TOTAL),
    )
    with pytest.raises(SystemExit):
        cli._prefetch_flash_1214(force_disk_check=False)
    assert len(resolved) == 1


@pytest.mark.parametrize("chat_spawn", [True, False])
@pytest.mark.parametrize(
    ("parent_admitted", "downloads"), [("0", False), (None, True), ("junk", True)]
)
def test_started_server_keeps_the_parent_admitted_amount(
    host, monkeypatch, parent_admitted, downloads, chat_spawn
):
    # chat marks the servers it starts; run and bench servers only inherit
    # the environment. Both must follow the amount their parent showed.
    run, resolved = host
    monkeypatch.setenv("RAPID_MLX_AUTO_PULL", "1")
    if chat_spawn:
        monkeypatch.setenv("RAPID_MLX_CHAT_SPAWN", "1")
    if parent_admitted is not None:
        monkeypatch.setenv(ADMITTED_ENV, parent_admitted)
    if downloads:
        run("serve", TOTAL)
    else:
        with pytest.raises(SystemExit):
            run("serve", TOTAL)
    assert len(resolved) == (1 if downloads else 0)
    # What this process admitted is what its own children will inherit.
    assert os.environ.get(ADMITTED_ENV) == (
        "0" if downloads or parent_admitted == "0" else None
    )


@pytest.mark.parametrize("admitted", [0, 6_400_000])
def test_every_started_server_inherits_the_admitted_amount(monkeypatch, admitted):
    # Registered through setenv so teardown removes what the gate writes.
    monkeypatch.setenv(ADMITTED_ENV, "")
    monkeypatch.delenv(ADMITTED_ENV)
    monkeypatch.setattr(cli, "_flash_1214_admitted_bytes", None)
    cli._admit_flash_1214_download(admitted)
    # The chat, run and bench spawners all start from a copy of os.environ.
    assert os.environ.copy()[ADMITTED_ENV] == str(admitted)


def test_chat_model_switch_asks_again_and_admits_the_new_amount(
    host, monkeypatch, capsys
):
    # Flash 1214 loaded earlier in this chat (nothing more admitted), the
    # files have since gone, and the user switches back to it.
    _, resolved = host
    monkeypatch.setattr(cli, "_flash_1214_admitted_bytes", 0)
    monkeypatch.setattr(
        product,
        "flash_1214_cache_status",
        lambda: product.Flash1214CacheStatus(TOTAL, TOTAL),
    )
    answers = []
    monkeypatch.setattr(
        _download_gate,
        "confirm_or_abort",
        lambda name, size, **kwargs: answers.append((name, size, kwargs)),
    )
    assert cli._admit_flash_1214_switch() is True
    assert answers == [(ALIAS, TOTAL, {"threshold_bytes": 1})]
    cli._prefetch_flash_1214(force_disk_check=False)
    assert len(resolved) == 1 and cli._flash_1214_admitted_bytes == 0


def test_chat_model_switch_declined_downloads_nothing(host, monkeypatch):
    _, resolved = host
    monkeypatch.setattr(cli, "_flash_1214_admitted_bytes", 0)
    monkeypatch.setattr(
        product,
        "flash_1214_cache_status",
        lambda: product.Flash1214CacheStatus(TOTAL, TOTAL),
    )

    def decline(*_args, **_kwargs):
        raise SystemExit(1)

    monkeypatch.setattr(_download_gate, "confirm_or_abort", decline)
    assert cli._admit_flash_1214_switch() is False
    assert not resolved and cli._flash_1214_admitted_bytes == 0


def test_tier_bench_fetches_once_before_starting_servers(host, monkeypatch):
    # Tier runs restart their server after a failure. The download shown at
    # the gate is spent by the bench process itself, so a restarted server
    # can never repeat it.
    run, resolved = host
    monkeypatch.setenv("RAPID_MLX_AUTO_PULL", "1")
    seen = []

    def tiers(*_args, **_kwargs):
        seen.append((len(resolved), os.environ.get(ADMITTED_ENV)))
        return 0

    monkeypatch.setattr("rapid_mlx.bench.tier_runner.run_tier", tiers)
    with pytest.raises(SystemExit) as done:
        run("bench", TOTAL, "--tier", "smoke")
    assert done.value.code == 0
    assert seen == [(1, "0")]
