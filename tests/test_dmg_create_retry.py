"""``dmg.sh`` retries a transient ``hdiutil create`` failure, then gives up."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "apps/rapid-mac/scripts/dmg.sh"

# ``create`` fails FAILS times; ``attach`` stops the script, because the rest
# of it needs a real disk image.
FAKE_HDIUTIL = """#!/bin/bash
echo "$1" >> "$CALLS"
case "$1" in
  create)
    [ "$(grep -c '^create$' "$CALLS")" -gt "$FAILS" ] && exit 0
    echo "hdiutil: create failed - Resource busy" >&2
    exit 1 ;;
  *) exit 42 ;;
esac
"""


@pytest.mark.parametrize(
    ("fails", "creates", "code"), [(0, 1, 42), (2, 3, 42), (9, 3, 1)]
)
def test_dmg_create_is_retried_up_to_three_times(tmp_path, fails, creates, code):
    app = tmp_path / "build/Rapid-MLX Desktop.app"
    app.mkdir(parents=True)
    script = tmp_path / "scripts/dmg.sh"
    script.parent.mkdir()
    shutil.copy(SCRIPT, script)
    fake = tmp_path / "bin/hdiutil"
    fake.parent.mkdir()
    fake.write_text(FAKE_HDIUTIL)
    fake.chmod(0o755)
    calls = tmp_path / "calls"

    result = subprocess.run(
        ["bash", str(script)],
        env={
            **os.environ,
            "PATH": f"{fake.parent}:{os.environ['PATH']}",
            "CALLS": str(calls),
            "FAILS": str(fails),
            "DMG_RETRY_DELAY_SECONDS": "0",
        },
        capture_output=True,
        text=True,
    )

    assert result.returncode == code, result.stderr
    assert calls.read_text().split().count("create") == creates
    assert ("attach" in calls.read_text().split()) == (code == 42)
    assert not (tmp_path / "build/dmg-staging").exists()
