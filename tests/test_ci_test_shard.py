import configparser
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from scripts.ci_test_durations import durations_from_logs
from scripts.ci_test_shard import TestFile, discover, ignored_paths, partition

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_discovery_pattern_matches_pytest_config() -> None:
    parser = configparser.ConfigParser()
    parser.read(REPO_ROOT / "pytest.ini")
    assert parser["pytest"]["python_files"].split() == ["test_*.py"]


def test_pytest_ini_is_the_only_pytest_config() -> None:
    # pytest.ini wins over pyproject.toml, so a [tool.pytest.ini_options]
    # table there is silently ignored and drifts from the real config.
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    assert "pytest" not in pyproject.get("tool", {})


def _run_warning_policy_probe(
    tmp_path: Path, name: str, source: str
) -> subprocess.CompletedProcess[str]:
    probe = tmp_path / f"test_{name}.py"
    probe.parent.mkdir(parents=True)
    probe.write_text(source, encoding="utf-8")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-c",
            str(REPO_ROOT / "pytest.ini"),
            "-o",
            "addopts=",
            str(probe),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_pytest_warning_policy_contract_in_isolated_processes(tmp_path: Path) -> None:
    rapid_owned = _run_warning_policy_probe(
        tmp_path / "rapid-owned",
        "rapid_owned",
        """
import warnings

def test_warning():
    warnings.warn_explicit(
        "rapid-owned warning",
        DeprecationWarning,
        __file__,
        1,
        module="rapid_mlx.warning_policy_probe",
    )
""",
    )
    assert rapid_owned.returncode != 0
    assert "DeprecationWarning: rapid-owned warning" in (
        rapid_owned.stdout + rapid_owned.stderr
    )

    third_party = _run_warning_policy_probe(
        tmp_path / "third-party",
        "third_party",
        """
import warnings

def test_warning():
    warnings.warn_explicit(
        "third-party warning",
        DeprecationWarning,
        __file__,
        1,
        module="third_party.warning_policy_probe",
    )
""",
    )
    third_party_output = third_party.stdout + third_party.stderr
    assert third_party.returncode == 0, third_party_output
    assert "warnings summary" in third_party_output
    assert "DeprecationWarning: third-party warning" in third_party_output

    collection = _run_warning_policy_probe(
        tmp_path / "collection",
        "collection",
        """
class TestUncollectable:
    def __init__(self):
        pass

def test_control():
    pass
""",
    )
    assert collection.returncode != 0
    assert "PytestCollectionWarning" in collection.stdout + collection.stderr

    pytest_deprecation = _run_warning_policy_probe(
        tmp_path / "pytest-deprecation",
        "pytest_deprecation",
        """
import warnings
import pytest
import yaml

def test_warning():
    warnings.warn(pytest.PytestDeprecationWarning("pytest deprecation"))
""",
    )
    assert pytest_deprecation.returncode != 0
    assert "PytestDeprecationWarning" in (
        pytest_deprecation.stdout + pytest_deprecation.stderr
    )


def _write(path: Path, lines: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("pass\n" * lines)


def test_partition_is_deterministic_balanced_and_file_atomic() -> None:
    files = [
        TestFile("tests/test_slow.py", 11),
        TestFile("tests/test_medium.py", 7),
        TestFile("tests/test_small_a.py", 4),
        TestFile("tests/test_small_b.py", 3),
        TestFile("tests/test_tiny.py", 1),
    ]

    first = partition(files, 3)
    second = partition(reversed(files), 3)

    assert first == second
    flattened = [item.path for shard in first for item in shard]
    assert sorted(flattened) == sorted(item.path for item in files)
    assert len(flattened) == len(set(flattened))
    weights = [sum(item.weight for item in shard) for shard in first]
    assert max(weights) - min(weights) <= max(item.weight for item in files)


def test_discovery_separates_ordinary_headless_and_integration(tmp_path: Path) -> None:
    _write(tmp_path / "tests/test_root.py", 2)
    _write(tmp_path / "tests/unit/test_nested.py", 3)
    _write(tmp_path / "tests/headless_mlx/test_fake.py", 4)
    _write(tmp_path / "tests/integrations/test_live.py", 5)
    _write(tmp_path / "tests/helper.py", 6)

    ordinary = discover(tmp_path, "ordinary")
    headless = discover(tmp_path, "headless")

    assert [(item.path, item.weight) for item in ordinary] == [
        ("tests/test_root.py", 2),
        ("tests/unit/test_nested.py", 3),
    ]
    assert [(item.path, item.weight) for item in headless] == [
        ("tests/headless_mlx/test_fake.py", 4)
    ]


def test_ignored_paths_make_shards_disjoint_and_complete(tmp_path: Path) -> None:
    for index, lines in enumerate((12, 8, 5, 3, 2, 1), start=1):
        _write(tmp_path / f"tests/test_{index}.py", lines)
    all_paths = {item.path for item in discover(tmp_path, "ordinary")}

    selected_sets = []
    for shard_index in (1, 2, 3):
        ignored = {
            value.removeprefix("--ignore=")
            for value in ignored_paths(tmp_path, "ordinary", shard_index, 3)
        }
        selected_sets.append(all_paths - ignored)

    assert set.union(*selected_sets) == all_paths
    assert all(selected_sets)
    assert all(
        selected_sets[left].isdisjoint(selected_sets[right])
        for left in range(3)
        for right in range(left + 1, 3)
    )


@pytest.mark.parametrize("index", (0, 4))
def test_invalid_shard_index_fails(tmp_path: Path, index: int) -> None:
    _write(tmp_path / "tests/test_one.py", 1)
    with pytest.raises(ValueError, match="shard index"):
        ignored_paths(tmp_path, "ordinary", index, 3)


def _configured_repository_shards(suite: str) -> int:
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/ci.yml").read_text())
    job = workflow["jobs"]["test-matrix"]
    script = next(
        step["run"]
        for step in job["steps"]
        if step.get("name") == "Run unit tests (no MLX required)"
    )
    counts = re.findall(
        r"--suite (ordinary|headless).*?--shard-count (\d+)", script, re.S
    )
    assert len(counts) == 2 and {name for name, _ in counts} == {"ordinary", "headless"}
    count = int(dict(counts)[suite])
    matrix = job["strategy"]["matrix"]
    if isinstance(matrix, dict):
        shards = matrix["shard"]
    else:
        # The source routing pilot emits a smaller interpreter set, but its
        # full candidate matrix and both planners must still agree on shards.
        assert matrix == "${{ fromJSON(needs.changes.outputs.test_matrix) }}"
        outputs = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/classify_ci_changes.py"),
                    "--force-full",
                    "rapid_mlx/cli.py",
                ],
                text=True,
            )
        )
        shards = sorted(
            {item["shard"] for item in json.loads(outputs["test_matrix"])["include"]}
        )
    assert sorted(shards) == list(range(1, count + 1))
    return count


def _assert_repository_enrollment(suite: str, shard_count: int, planner) -> None:
    # Enumerate independently of discover/partition so omissions in their
    # input universe cannot be hidden by comparing a planner to itself.
    universe = {
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "tests").rglob("test_*.py")
        if not path.relative_to(REPO_ROOT).as_posix().startswith("tests/integrations/")
        and (
            path.relative_to(REPO_ROOT).as_posix().startswith("tests/headless_mlx/")
            == (suite == "headless")
        )
    }
    assert universe
    selected = []
    for index in range(1, shard_count + 1):
        ignored = set(planner(REPO_ROOT, suite, index, shard_count))
        assert ignored <= universe
        selected.append(universe - ignored)
    assert all(selected)
    assert set.union(*selected) == universe
    assert sum(map(len, selected)) == len(universe)


@pytest.mark.parametrize("suite", ["ordinary", "headless"])
def test_actual_repository_enrollment_matches_configured_shards(suite: str) -> None:
    _assert_repository_enrollment(
        suite, _configured_repository_shards(suite), ignored_paths
    )


def test_actual_repository_enrollment_detects_planner_omission() -> None:
    omitted = "tests/test_ci_test_shard.py"

    def incomplete(root, suite, index, count):
        return [*ignored_paths(root, suite, index, count), omitted]

    with pytest.raises(AssertionError):
        _assert_repository_enrollment(
            "ordinary", _configured_repository_shards("ordinary"), incomplete
        )


def test_recorded_durations_balance_expensive_files_without_changing_enrollment(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "tests/test_short_but_slow.py", 1)
    _write(tmp_path / "tests/test_long_but_fast.py", 100)
    _write(tmp_path / "tests/test_new.py", 10)
    (tmp_path / "config").mkdir()
    (tmp_path / "config/ci-test-durations.json").write_text(
        json.dumps(
            {
                "files": {
                    "tests/test_short_but_slow.py": 1000,
                    "tests/test_long_but_fast.py": 2,
                    "tests/test_deleted.py": 9999,
                }
            }
        )
    )
    files = discover(tmp_path, "ordinary")
    assert {item.path: item.weight for item in files} == {
        "tests/test_short_but_slow.py": 1000,
        "tests/test_long_but_fast.py": 2,
        "tests/test_new.py": 10,
    }
    shards = partition(files, 2)
    assert [item.path for item in shards[0]] == ["tests/test_short_but_slow.py"]
    assert {item.path for item in shards[1]} == {
        "tests/test_long_but_fast.py",
        "tests/test_new.py",
    }


def test_recorded_repository_weights_are_positive_and_isolate_heavy_suites() -> None:
    weights = json.loads((REPO_ROOT / "config/ci-test-durations.json").read_text())[
        "files"
    ]
    assert weights and all(
        type(value) is int and value > 0 for value in weights.values()
    )
    shards = partition(discover(REPO_ROOT, "ordinary"), 3)
    owners = {item.path: index for index, shard in enumerate(shards) for item in shard}
    assert (
        owners["tests/test_streaming_marker_conformance.py"]
        != owners["tests/test_undeclared_tools_all_parsers.py"]
    )
    totals = [sum(item.weight for item in shard) for shard in shards]
    assert max(totals) / min(totals) < 1.01


def _log(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "shard.log"
    path.write_text("".join(f"2027-01-01T10:00:{line}\n" for line in lines))
    return path


def test_durations_from_a_serial_log(tmp_path: Path) -> None:
    log = _log(
        tmp_path,
        "00.0000000Z ==== test session starts ====",
        "01.0000000Z tests/test_a.py::test_one PASSED [ 25%]",
        "03.5000000Z tests/test_a.py::test_two[x y] SKIPPED (why) [ 50%]",
        "04.0000000Z tests/test_b.py::test_three FAILED [ 75%]",
    )
    assert durations_from_logs([log]) == {
        "tests/test_a.py": 2500,
        "tests/test_b.py": 500,
    }


def test_durations_from_a_parallel_log_time_each_worker_alone(tmp_path: Path) -> None:
    log = _log(
        tmp_path,
        "00.0000000Z ==== test session starts ====",
        "00.5000000Z tests/test_a.py::test_one ",
        "01.0000000Z [gw0] [ 10%] PASSED tests/test_a.py::test_one ",
        "02.0000000Z [gw1] [ 20%] PASSED tests/test_b.py::test_two ",
        "05.0000000Z [gw0] [ 30%] SKIPPED tests/test_a.py::test_three ",
        "05.5000000Z [gw1] [100%] FAILED tests/test_b.py::test_four[x y] ",
    )
    assert durations_from_logs([log]) == {
        "tests/test_a.py": 4000,
        "tests/test_b.py": 3500,
    }


def test_durations_reject_logs_that_cannot_be_timed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no ordinary verbose results"):
        durations_from_logs([_log(tmp_path, "00.0000000Z nothing here")])
    backwards = _log(
        tmp_path,
        "02.0000000Z [gw0] [ 50%] PASSED tests/test_a.py::test_one ",
        "01.0000000Z [gw0] [100%] PASSED tests/test_a.py::test_two ",
    )
    with pytest.raises(ValueError, match="nonmonotonic"):
        durations_from_logs([backwards])
