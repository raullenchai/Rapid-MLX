#!/usr/bin/env python3
"""Regenerate ordinary-suite shard weights from timestamped verbose logs."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

STATUS = r"(?:PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)"
STAMP = r"^(\d{4}-\d\d-\d\dT\S+Z)\s+"
RESULT = re.compile(STAMP + r"(tests/\S+?\.py)::.*\s" + STATUS + r"(?:\s|$)")
# pytest-xdist prints the worker and the outcome before the test name.
WORKER_RESULT = re.compile(
    STAMP + r"\[(gw\d+)\]\s+\[\s*\d+%\]\s+" + STATUS + r"\s+(tests/\S+?\.py)::"
)


def durations_from_logs(paths: list[Path]) -> dict[str, int]:
    totals: dict[str, float] = defaultdict(float)
    for path in paths:
        # Each worker runs its own tests one after another, so a result is timed
        # from the previous result of the same worker ("" without workers).
        previous: dict[str, datetime] = {}
        count = 0
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if "test session starts" in line:
                previous = {}
            if match := WORKER_RESULT.match(line):
                stamp, worker, filename = match.groups()
            elif match := RESULT.match(line):
                stamp, filename = match.groups()
                worker = ""
            else:
                continue
            current = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            before = previous.get(worker)
            if before is not None and current < before:
                raise ValueError(f"nonmonotonic result timestamps in {path}")
            if not filename.startswith(("tests/headless_mlx/", "tests/integrations/")):
                totals[filename] += (
                    (current - before).total_seconds() * 1000
                    if before is not None
                    else 0
                )
                count += 1
            previous[worker] = current
        if not count:
            raise ValueError(f"no ordinary verbose results in {path}")
    return {name: max(1, round(value)) for name, value in sorted(totals.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-log", type=Path, nargs="+", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("config/ci-test-durations.json")
    )
    args = parser.parse_args()
    payload = {
        "source": args.source,
        "unit": "milliseconds",
        "description": (
            "Python 3.12 ordinary-suite weights from timestamp deltas between "
            "consecutive verbose test results of one worker, summed by file. Includes fixture "
            "and log overhead; not pytest call-only timings. The first result "
            "in each session has no preceding delta. Unknown files retain a "
            "one-millisecond-per-line estimate. Regenerate after substantial "
            "suite changes with scripts/ci_test_durations.py --from-log LOG... "
            "--source RUN_URL."
        ),
        "files": durations_from_logs(args.from_log),
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
