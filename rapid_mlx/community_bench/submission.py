# SPDX-License-Identifier: Apache-2.0
"""Submission flow for ``rapid-mlx bench --submit``.

Three responsibilities, in order:

1. **Build** — assemble the JSON payload from the
   ``hardware``/``runner`` outputs in a shape that exactly matches
   ``community-benchmarks/schema.json``. Pure function; no I/O.
2. **Consent** — pretty-print the payload to the terminal and require
   an explicit ``y`` keystroke. Default is no. The bytes that get
   shown ARE the bytes that get written; we don't decorate-then-strip.
3. **Submit** — save a local copy, then POST the payload to the
   community board. See ``upload.py``.

   This step used to commit the file into a checkout of Rapid-MLX and
   open a pull request via ``gh``. That gated the feature on the cwd
   being a git repo with a remote pointing at upstream — which nobody
   who ran ``pip install rapid-mlx`` or ``brew install rapid-mlx`` has,
   so ``--submit`` returned exit 2 for the entire install base before it
   ever collected a number. The local copy is written BEFORE the network
   call, so a submission is never lost to an offline machine: the user
   can retry, and the server dedupes on ``submission_id``.

Imports are deferred inside functions so loading the module on a
non-Apple-Silicon dev box (for unit testing) doesn't drag in MLX.
"""

from __future__ import annotations

import json
import re
import sys
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .hardware import Hardware, Software
from .runner import SCHEMA_VERSION, BenchResult, standardized_config_dict


def _new_submission_id() -> str:
    """First 12 lowercase hex chars of a fresh uuid4.

    12 chars = 48 bits of entropy ⇒ collision probability is negligible
    at the scale of a community DB. Schema pins this exact format with
    a regex so any drift fails CI.
    """
    return uuid.uuid4().hex[:12]


def _slugify(s: str) -> str:
    """Lowercase + non-alnum → ``-``, collapse runs, strip ends.

    Used only for filenames (``20260615-apple-m3-ultra-qwen3.5-9b-4bit-abc.json``).
    The schema fields themselves keep the original case ("Apple M3 Ultra").
    """
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-")


def build_submission_payload(
    hardware: Hardware,
    software: Software,
    alias: str,
    hf_path: str,
    bench: BenchResult,
    notes: str | None,
    now: datetime | None = None,
    *,
    tier: str | None = None,
    smoke_result: dict | None = None,
    harness_result: dict | None = None,
    spec_decode: dict | None = None,
    run_group: str | None = None,
) -> dict:
    """Build the full JSON payload for one submission.

    Pure: no I/O, no clock reads unless ``now`` is None (in which case
    we stamp ``datetime.now(timezone.utc)`` — the only place the wall
    clock enters the submission). All other fields come from the caller.

    The returned dict's key order matches the schema's ``required`` list
    so that ``json.dumps(indent=2)`` produces a stable, readable layout
    when shown to the user for consent.

    Schema v2 optional kwargs:

    - ``tier`` — which bench tier produced this submission
      (``"speed"`` | ``"smoke"`` | ``"harness"`` | ``"all"``). If
      ``None``, the field is omitted entirely so the aggregator treats
      the row as v1-equivalent. This keeps the byte-for-byte equivalence
      with v1 that the existing ``--submit`` flow relies on, modulo the
      version integer itself.
    - ``smoke_result`` — required iff ``tier in ("smoke", "all")``. The
      schema enforces the same invariant via a top-level ``allOf``
      conditional, and we ALSO ``ValueError`` here so a misuse from a
      future caller surfaces immediately rather than as a schema
      validation failure two layers up.
    - ``harness_result`` — required iff ``tier in ("harness", "all")``.
      Same coupling as ``smoke_result``.

    The ``schema_version`` field on the wire is always
    ``SCHEMA_VERSION`` (currently 2). v2 with no new fields is a
    superset of v1 — the aggregator can ignore the bump and treat the
    row as a speed-only submission, which is the design contract.
    """
    submitted_at = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    # The schema expects ``date-time`` format; the ``+00:00`` suffix is
    # the canonical ISO 8601 UTC form (NOT bare 'Z', NOT naive). Strip
    # any sub-second precision so two clean submissions a moment apart
    # don't look like noise.

    # Validate the tier ↔ result coupling at the boundary. The schema's
    # ``allOf`` block enforces the same thing in CI, but failing here
    # with a clear Python-side error message is friendlier for the
    # future CLI code that wires this up — schema errors surface as
    # opaque jsonschema messages with full property paths.
    if tier is not None and tier not in ("speed", "smoke", "harness", "all"):
        raise ValueError(f"tier must be one of speed/smoke/harness/all, got {tier!r}")
    if tier in ("smoke", "all") and smoke_result is None:
        raise ValueError(f"tier={tier!r} requires smoke_result to be populated")
    if tier in ("harness", "all") and harness_result is None:
        raise ValueError(f"tier={tier!r} requires harness_result to be populated")
    # Inverse: passing a result without the matching tier would land an
    # ambiguous payload in the corpus (aggregator doesn't know which
    # tier produced it). Cheaper to reject here than to debug a
    # mis-labelled row in the dashboard later.
    if smoke_result is not None and tier not in ("smoke", "all"):
        raise ValueError(
            f"smoke_result was provided but tier={tier!r} does not include "
            f"the smoke bucket (must be 'smoke' or 'all')"
        )
    if harness_result is not None and tier not in ("harness", "all"):
        raise ValueError(
            f"harness_result was provided but tier={tier!r} does not "
            f"include the harness bucket (must be 'harness' or 'all')"
        )

    payload: dict = {
        "schema_version": SCHEMA_VERSION,
        "submission_id": _new_submission_id(),
        "submitted_at": submitted_at,
        "hardware": asdict(hardware),
        "software": asdict(software),
        "model": {"alias": alias, "hf_path": hf_path},
        "config": standardized_config_dict(
            bench.sampling, bench.prompt_hash, spec_decode=spec_decode
        ),
        "buckets": {
            "short": bench.short.to_schema_dict(),
            "long": bench.long.to_schema_dict(),
        },
    }
    if notes is not None:
        payload["notes"] = notes
    if bench.peak_ram_mb is not None:
        payload["peak_ram_mb"] = bench.peak_ram_mb
    # v2 optional fields — only emit when populated so the wire shape
    # for a default (tier=None) v2 submission is byte-equivalent to a
    # v1 submission modulo the version integer. The snapshot test for
    # this lives in tests/test_payload_builder_v2_kwargs.py.
    if tier is not None:
        payload["tier"] = tier
    if smoke_result is not None:
        payload["smoke_result"] = smoke_result
    if harness_result is not None:
        payload["harness_result"] = harness_result
    # v3: links the arms of one A/B. Only meaningful when the same
    # invocation produced both a baseline and an accelerated run on this
    # machine — the board refuses to compute a speedup without it, because
    # comparing medians across contributors is how a leaderboard ends up
    # publishing numbers nobody can reproduce.
    if run_group is not None:
        payload["run_group"] = run_group
    return payload


def _submission_filename(payload: dict) -> str:
    """``<YYYYMMDD>-<chip-slug>-<alias-slug>-<id>.json``.

    Ordering chosen so ``ls`` sorts by date naturally — a reviewer
    scanning the directory by hand sees newest at the bottom on every
    standard ``ls`` output.
    """
    date = payload["submitted_at"].split("T")[0].replace("-", "")
    chip = _slugify(payload["hardware"]["chip"])
    alias = _slugify(payload["model"]["alias"])
    sid = payload["submission_id"]
    return f"{date}-{chip}-{alias}-{sid}.json"


def _pretty(payload: dict) -> str:
    """Stable indent=2 JSON. Same encoding as what gets written to disk
    so the user reviews exactly the bytes they're submitting."""
    return json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False)


def _ask_consent(
    payload: dict, *, target: str | None = None, stdin=None, stdout=None
) -> bool:
    """Show the payload and read a single y/N line.

    Default = N. Only ``y`` or ``yes`` (case-insensitive, stripped)
    counts as consent. EOF (piped non-interactive stdin) also counts
    as N — refusing to submit silently in CI is the safer default,
    even though ``--submit`` should never be run non-interactively
    anyway.
    """
    out = stdout or sys.stdout
    inp = stdin or sys.stdin

    print("", file=out)
    dest = target or "https://rapidmlx.com/api/benchmarks"
    print(
        f"About to publish the following to the community benchmark board at {dest}:",
        file=out,
    )
    print("=" * 72, file=out)
    print(_pretty(payload), file=out)
    print("=" * 72, file=out)
    # This text must describe what actually happens. It previously described
    # `git fetch` / fork creation / `gh pr create` — accurate for the old PR
    # flow, and a lie the moment submission became an HTTP POST. A consent
    # prompt that misdescribes the action is worse than no prompt.
    print(
        "Everything shown above becomes PUBLIC, including your Mac's chip "
        "and RAM size. Nothing has left your machine yet.",
        file=out,
    )
    # The destination is interpolated, never hardcoded: RAPID_MLX_BENCH_BOARD_URL
    # can point this anywhere, and a consent screen that names a host the
    # payload is not going to is worse than no consent screen at all.
    print(
        f"Pressing [y] does two things: saves a copy under ~/.rapid-mlx/ and "
        f"sends one HTTPS POST to {dest}. What you see above is everything "
        f"that is sent \u2014 nothing is added on the way out. Your prompts, "
        f"your files and your IP address are not in it, and neither is any "
        f"hardware serial: the id attached to your submission is random per "
        f"install and resettable by deleting ~/.rapid-mlx/bench-install-id. "
        f"(If another run on this machine registers an id first, that one "
        f"is used instead and the change is printed.)",
        file=out,
    )
    print("Press [Enter] to cancel.", file=out)
    out.flush()

    try:
        answer = inp.readline()
    except EOFError:
        return False
    if not answer:  # EOF
        return False
    return answer.strip().lower() in {"y", "yes"}


def _print_thanks(payload: dict, *, stdout) -> None:
    """Closing UX. The user just gave us real data — say so."""
    print("", file=stdout)
    print("  Thank you for contributing to the Rapid-MLX community", file=stdout)
    print(
        "  performance database! Every submission tightens the median",
        file=stdout,
    )
    print("  for everyone running this combo:", file=stdout)
    print(
        f"    {payload['hardware']['chip']} ({payload['hardware']['ram_gb']} GB) "
        f"× {payload['model']['alias']}",
        file=stdout,
    )
    print(
        "  Your numbers are on the board at https://rapidmlx.com/leaderboard.",
        file=stdout,
    )


def _local_copy_dir() -> Path:
    """Where a submitted run is archived on the contributor's own machine."""
    import os

    root = os.environ.get("RAPID_MLX_HOME", "").strip()
    base = Path(root) if root else Path.home() / ".rapid-mlx"
    return base / "bench-submissions"


def _save_local_copy(payload: dict) -> Path | None:
    """Write the payload next to the user's config. Never raises.

    Deliberately BEFORE the network call. If the board is unreachable the
    run is still on disk, so a contributor never loses a 5-round benchmark to a
    flaky connection — they can retry and the server dedupes on
    ``submission_id``.
    """
    try:
        d = _local_copy_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / _submission_filename(payload)
        path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
        return path
    except OSError:
        return None


def submit_interactive(
    payload: dict,
    repo_root: Path | None = None,
    *,
    stdin=None,
    stdout=None,
    url: str | None = None,
) -> int:
    """Consent, archive locally, then POST to the community board.

    Returns 0 on success or graceful user-cancel (typing 'n' is not an
    error), non-zero when the board refused or was unreachable so a
    scripted matrix run notices.

    ``repo_root`` is accepted and ignored. It was required when submission
    meant opening a pull request from a checkout; keeping the parameter
    means ``--repo-root`` and existing callers do not break.
    """
    out = stdout or sys.stdout

    from .upload import (
        SubmitError,
        board_url,
        commit_install_id,
        peek_install_id,
        post_submission,
    )

    # Resolve the destination FIRST and inside the guarded region: an invalid
    # RAPID_MLX_BENCH_BOARD_URL raises, and an uncaught traceback is not the
    # documented "non-zero exit" contract.
    try:
        target = url or board_url()
    except SubmitError as exc:
        print(f"  Error: {exc}", file=out)
        return 2

    # Peek, do not persist. The consent screen shows the exact payload and
    # says nothing has been written — so declining must leave no trace,
    # including no id file.
    candidate = peek_install_id()
    wire = dict(payload)
    # install_id is a v3 field, and the schema forbids a payload that declares
    # an older version from carrying newer fields — otherwise schema_version
    # tells the aggregator nothing.
    v3 = int(wire.get("schema_version", SCHEMA_VERSION)) >= 3
    if v3:
        wire["install_id"] = candidate

    if not _ask_consent(wire, target=target, stdin=stdin, stdout=out):
        print("\n  Submission cancelled. Nothing was written or sent.", file=out)
        return 0

    # Consent given: now the id may be committed. If another process won the
    # race we adopt its value, so one machine never reports as two installs.
    if v3:
        settled = commit_install_id(candidate)
        wire["install_id"] = settled
        if settled != candidate:
            print(
                f"  (another run on this machine registered first; your board "
                f"id is {settled})",
                file=out,
            )

    # The archive records the submission that was sent, so a contributor can
    # compare their copy against what the board publishes.
    saved = _save_local_copy(wire)
    if saved is not None:
        print(f"\n  Saved a local copy to {saved}", file=out)
    else:
        print(
            "\n  WARNING: could not save a local copy (is the disk full or "
            "read-only?). If the upload below fails, this run is lost and you "
            "will have to rerun the benchmark.",
            file=out,
        )

    print(f"  Submitting to {target} …", file=out)
    try:
        resp = post_submission(wire, url=target)
    except SubmitError as exc:
        print(f"\n  Submission failed: {exc}", file=out)
        # Recovery advice comes from here, where `saved` is actually known.
        if saved is not None:
            print(
                f"  Your run is safe at {saved} — rerun the same command to "
                f"retry; duplicate sends are ignored by the board.",
                file=out,
            )
        else:
            print(
                "  No local copy was written, so this run is gone — rerun the "
                "benchmark to try again.",
                file=out,
            )
        return 1

    if isinstance(resp, dict) and resp.get("already"):
        print("  Already on the board (duplicate submission ignored).", file=out)
    else:
        print("  Accepted.", file=out)

    # The board derives a stable pseudonym from the install id and echoes it
    # here. We print what the SERVER said rather than deriving it locally:
    # two word lists in two languages would eventually drift, and the first
    # drift makes this line announce a name that is not on the board.
    who = (resp.get("contributor") if isinstance(resp, dict) else None) or {}
    if who.get("name"):
        tag = who.get("tag")
        print(
            f"  You appear on the board as: {who['name']}"
            + (f"\u00b7{tag}" if tag else ""),
            file=out,
        )

    _print_thanks(payload, stdout=out)
    return 0


__all__ = [
    "build_submission_payload",
    "submit_interactive",
]
