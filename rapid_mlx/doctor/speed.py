# SPDX-License-Identifier: Apache-2.0
"""Opt-in model speed diagnosis using the registered community benchmark."""

from __future__ import annotations

import json
import math
import shlex
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from statistics import median
from urllib.request import urlopen

from rapid_mlx.community_bench import cli as benchmark_cli
from rapid_mlx.community_bench import hardware
from rapid_mlx.community_bench.workspace import plan_for_alias
from rapid_mlx.leaderboard_links import mac_url
from rapid_mlx.model_aliases import catalog_alias_for, catalog_identity
from rapid_mlx.model_metadata import hub_offline_mode_active

from .cli import _redact
from .env_health import _SPEED_CONDITION_FIXES

_CASE = "pp2048-tg512"
_DEFAULT = "qwen3.5-9b-4bit"
_SUMMARY_URL = "https://rapidmlx.com/api/benchmarks/community/summary"


def _resolve(requested: str) -> tuple[str, str, str | None]:
    alias = catalog_identity(requested)
    if alias is not None:
        try:
            plan = plan_for_alias(alias)
            if any(c["case_id"] == _CASE for c in plan["workload"]["cases"]):
                return alias, plan["model"]["repo_id"], None
        except ValueError:
            pass
    plan = plan_for_alias(_DEFAULT)
    note = f"No registered text speed benchmark for {_redact(requested)!r}. Measuring {_DEFAULT} instead."
    return _DEFAULT, plan["model"]["repo_id"], note


def _measure(alias: str, *, progress: bool) -> dict:
    command = [sys.executable, "-m", "rapid_mlx", "benchmark", "run", alias, "--json"]
    if progress:
        command.append("--progress")
    with (
        ThreadPoolExecutor(1) as reader,
        subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        ) as child,
    ):
        assert child.stdout is not None and child.stderr is not None
        stdout = reader.submit(child.stdout.read)
        stderr_lines = []
        for line in child.stderr:
            if line.startswith(benchmark_cli.PROGRESS_TAG):
                payload = line.removeprefix(benchmark_cli.PROGRESS_TAG)
                if progress and not payload.startswith("{"):
                    benchmark_cli._progress_to_stderr(payload.rstrip("\n"))
            elif stripped := line.strip():
                stderr_lines.append(stripped)
        status = child.wait()
        output = stdout.result()
    if status:
        for line in reversed(stderr_lines):
            try:
                error = json.loads(line)
            except ValueError:
                continue
            if isinstance(error, dict) and isinstance(error.get("error"), str):
                raise RuntimeError(error["error"])
        if stderr_lines:
            raise RuntimeError(stderr_lines[-1])
        raise RuntimeError(f"benchmark exited with status {status}")
    run = json.loads(output)
    if not isinstance(run, dict):
        raise ValueError("Expected a benchmark JSON object")
    return run


def _summary() -> tuple[list[dict], str | None]:
    if hub_offline_mode_active():
        return [], "Offline. Showing your measurement only."
    try:
        with urlopen(_SUMMARY_URL, timeout=5) as response:
            rows = json.load(response)["rows"]
        if isinstance(rows, list):
            return rows, None
    except (OSError, HTTPException, ValueError, KeyError, TypeError):
        pass
    return [], "Community measurements are unavailable. Showing your measurement only."


def _stats(rows: list[dict], local_method: str) -> dict | None:
    rates = defaultdict(list)
    matching_rates = defaultdict(list)
    methods = set()
    for row in rows:
        contributors = row.get("contributor_decode")
        if not isinstance(contributors, list):
            continue
        execution = row.get("execution")
        method = (
            execution.get("speculative_method") if isinstance(execution, dict) else None
        )
        method = method if isinstance(method, str) and method.isprintable() else "none"
        for person in contributors:
            if not isinstance(person, dict) or not isinstance(person.get("key"), str):
                continue
            rate = person.get("median")
            if (
                isinstance(rate, (int, float))
                and not isinstance(rate, bool)
                and 0 < rate < math.inf
            ):
                rates[person["key"]].append(rate)
                methods.add(method)
                if method == local_method:
                    matching_rates[person["key"]].append(rate)
    if not rates:
        return None
    # A person may appear in multiple configurations or RAM tiers.
    people = [median(values) for values in (matching_rates or rates).values()]
    return {
        "median": median(people),
        "min": min(people),
        "max": max(people),
        "n_contributors": len(people),
        "speculative_methods": [local_method] if matching_rates else sorted(methods),
        "method_fallback": not matching_rates,
    }


def _compare(
    rows: list[dict], chip: str, memory: int | None, repo: str, rate: float, method: str
):
    by_repo = defaultdict(list)
    for row in rows:
        if (
            isinstance(row, dict)
            and row.get("case_id") == _CASE
            and str(row.get("chip", "")).casefold() == chip.casefold()
            and isinstance(row.get("repo_id"), str)
        ):
            by_repo[row["repo_id"].casefold()].append(row)

    def exact(rows: list[dict]) -> list[dict]:
        return [row for row in rows if memory and row.get("memory_gib") == memory]

    model_rows = by_repo.pop(repo.casefold(), [])
    community = _stats(exact(model_rows), method)
    tier = "same_chip_and_memory"
    if not community or community["method_fallback"]:
        same_chip = _stats(model_rows, method)
        if not community or (same_chip and not same_chip["method_fallback"]):
            community, tier = same_chip, "same_chip"
    if community:
        community["match"] = tier

    alternatives = []
    for group in by_repo.values():
        alias = catalog_alias_for(group[0]["repo_id"])
        stats = _stats(exact(group), method) if alias else None
        if stats and stats["median"] >= 1.5 * rate:
            alternatives.append({"model": alias, **stats})
    alternatives.sort(key=lambda item: (-item["median"], item["model"]))
    return community, alternatives[:2]


def _verdict(rate: float, reference: float) -> str:
    if rate < 0.8 * reference:
        return "slower"
    if rate > 1.25 * reference:
        return "faster"
    return "normal"


def _render_conditions(before: dict | None, after: dict | None) -> None:
    causes = {
        "low_power_mode": "Low Power Mode is on",
        "thermal_state": "Mac was {} (thermal throttling)",
        "memory_pressure": "Memory pressure was {}",
        "power_source": "Running on battery",
    }
    healthy = (None, False, "unknown", "nominal", "normal", "ac")
    messages = []
    for key, cause in causes.items():
        for snapshot in (after or {}, before or {}):
            value = snapshot.get(key)
            if value not in healthy:
                messages.append(
                    f"{cause.format(value)} → {_SPEED_CONDITION_FIXES[key]}"
                )
                break
    for message in messages or ["No obvious cause found on this Mac."]:
        print(f"  {message}")


def _render_method(stats: dict, method: str, indent: str) -> None:
    if stats["method_fallback"]:
        methods = ", ".join(stats["speculative_methods"])
        print(f"{indent}Community runs used {methods}; yours used {method}")


def _render(report: dict) -> None:
    chip = report["chip"].removeprefix("Apple ")
    memory = report["memory_gib"]
    mac = f"{chip} · {memory} GB" if memory else chip
    print(f"◆ Speed · {report['model']} on {mac}")
    rate, method = report["decode_tps"], report["speculative_method"]
    print(f"  You                 {rate:.1f} tok/s")
    if community := report["community"]:
        exact = community["match"] == "same_chip_and_memory"
        label = "same chip, RAM, model" if exact else "fewer matching Macs"
        count = community["n_contributors"]
        people = "person" if count == 1 else "people"
        print(
            f"  Macs like yours     {community['min']:.1f} – {community['max']:.1f} tok/s"
            f"   ({count} {people} · {label})"
        )
        verdict = report["verdict"]
        peers = f"{chip} {memory} GB" if exact else chip
        if verdict == "normal":
            print(f"  ✓ Normal speed for this model on {peers} Macs")
        else:
            delta = abs(rate / community["median"] - 1)
            glyph = "✗" if verdict == "slower" else "✓"
            print(f"  {glyph} About {delta:.0%} {verdict} than other {peers} Macs")
        _render_method(community, method, "  ")
        if verdict == "slower":
            _render_conditions(report["conditions_before"], report["conditions_after"])
    elif report["community_note"]:
        print(f"  {report['community_note']}")
    if report["alternatives"]:
        print(f"  Faster on your Mac (community, {chip} {memory} GB)")
        for alt in report["alternatives"]:
            print(f"    {alt['model']}   {alt['min']:.1f} – {alt['max']:.1f} tok/s")
            _render_method(alt, method, "    ")
            print(f"    → rapid-mlx serve {alt['model']}")
    print(f"  Every model measured on this Mac: {report['leaderboard_url']}")


def _offer_share(report: dict, share_args: list[str]) -> None:
    print()
    if report["community"] is None and report["community_note"] is None:
        chip = report["chip"].removeprefix("Apple ")
        print(
            f"You'd be the first {chip} on this model. "
            "Add this run to the community leaderboard."
        )
    else:
        print(
            "Help people with a Mac like yours: add this run to the community leaderboard."
        )

    share_command = report["share_command"]
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(f"Share it: {share_command}")
        return

    try:
        answer = input("Share it? You'll see exactly what is sent first. [y/N] ")
    except (EOFError, KeyboardInterrupt):
        print()
        answer = ""
    if answer.strip().lower() in {"y", "yes"}:
        subprocess.run([sys.executable, "-m", "rapid_mlx", *share_args], check=False)
    else:
        print(f"Not shared. Share later: {share_command}")


def speed_command(model: str | None, *, json_output: bool) -> int:
    from rapid_mlx.cli import _scan_running_servers

    try:
        server = min(
            _scan_running_servers(),
            key=lambda row: (row[1] != "8000", row[0]),
            default=None,
        )
        if server:
            pid, port, server_model, _ = server
            payload = dict(schema_version=1, error="server_running")
            if server_model == "(unknown)" or not int(port):
                message = f"A Rapid-MLX server process (pid {pid}) is running."
                payload.update(pid=pid, message=message)
            else:
                message = f"A Rapid-MLX server is running {server_model}, configured for port {port}."
                payload.update(model=server_model, port=int(port))
            retry_model = model if model is not None else server_model
            retry = ["rapid-mlx", "doctor", "--speed"]
            if retry_model != "(unknown)":
                retry += ["--model", retry_model]
            retry_command = shlex.join(retry)
            if json_output:
                print(json.dumps(payload))
            else:
                print(
                    f"{message}\nIt holds that model's memory, so a second copy would"
                    f" skew the result.\nStop it first, then run: {retry_command}",
                    file=sys.stderr,
                )
            return 2
        alias, repo, model_note = _resolve(model if model is not None else _DEFAULT)
        if not json_output:
            print(model_note or f"Measuring {alias}…", file=sys.stderr, flush=True)
        run = _measure(alias, progress=not json_output)
        rates = benchmark_cli.decode_rates(
            [
                row
                for row in run["measurements"]
                if row["case_id"] == _CASE and row["completed"]
            ]
        )
        if not rates:
            raise RuntimeError(f"No completed {_CASE} decode measurements")
        rate = median(rates)
        machine = run["machine"]
        profile = machine["profile"]
        chip = profile["chip"]
        memory = profile.get("memory_gib") or hardware.host_memory_gib()
        language = run["execution"]["task"]["language"]
        method = language.get("speculative_decoding", {}).get("method") or "none"
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
    ) as exc:
        message = _redact(str(exc))
        if json_output:
            print(json.dumps({"schema_version": 1, "error": message}))
        else:
            print(f"Speed check failed: {message}", file=sys.stderr)
        return 1

    rows, note = _summary()
    community, alternatives = _compare(rows, chip, memory, repo, rate, method)
    run_id = run["run_id"]
    share_args = ["benchmark", "share", run_id]
    report = {
        "schema_version": 1,
        "model": alias,
        "repo_id": repo,
        "model_note": model_note,
        "case_id": _CASE,
        "run_id": run_id,
        "share_command": shlex.join(["rapid-mlx", *share_args]),
        "chip": chip,
        "memory_gib": memory,
        "decode_tps": rate,
        "speculative_method": method,
        "conditions_before": machine.get("conditions_before"),
        "conditions_after": machine.get("conditions_after"),
        "community": community,
        "community_note": note,
        "verdict": _verdict(rate, community["median"]) if community else None,
        "alternatives": alternatives,
        "leaderboard_url": mac_url(chip, memory),
    }
    if json_output:
        if community is None and note is None:
            report["community_note"] = (
                "You’d be the first for this model on this chip. "
                "Your result is the baseline for now."
            )
        print(json.dumps(report))
    else:
        _render(report)
        _offer_share(report, share_args)
    return 0
