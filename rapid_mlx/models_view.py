"""Short default view for ``rapid-mlx models``: the curated picks that fit this Mac.

The rows come from the same RAM-tier recommendation policy that ``recipe``,
the installer, and Desktop use, so there is one curated list, not two.
"""

from __future__ import annotations

import sys


def wants_short_view(args) -> bool:
    """Whether to print the short view instead of the full catalog table.

    Only a person at a terminal who asked for nothing specific gets it; piped
    output and every filter flag keep the full table that scripts and docs use.
    """
    if any(
        getattr(args, name, None) for name in ("all", "search", "modality", "cached")
    ):
        return False
    try:
        return bool(sys.stdout.isatty())
    except Exception:
        return False


def short_view_lines(
    ram_gb: float, *, chip: str | None = None, start_hint: str | None = None
) -> list[str] | None:
    """Return the short view for ``ram_gb``, or ``None`` to fall back to the table.

    ``start_hint`` is the first-run "start here" text for an install that has
    never run a model; it replaces the start line so there is one next command.
    """
    from rapid_mlx.model_aliases import resolve_profile
    from rapid_mlx.model_sizes import format_size
    from rapid_mlx.recommendations import (
        load_recommendation_tiers,
        starter_model_candidates,
    )

    tiers = load_recommendation_tiers(validate_catalog=False)
    if not ram_gb >= tiers[0].floor_gb:  # also false for NaN and unknown RAM
        return None
    footprints = {p.alias: p.footprint_gb for tier in tiers for p in tier.picks}
    rows: list = []
    for alias in starter_model_candidates(ram_gb, validate_catalog=False, chip=chip):
        profile = resolve_profile(alias)
        footprint = footprints.get(alias)
        if profile is None or footprint is None or footprint > ram_gb:
            continue
        rows.append((footprint, alias, format_size(profile.hf_path)))
    if not rows:
        return None
    # The policy's best pick stays first; the rest read largest to smallest.
    ordered = [rows[0], *sorted(rows[1:], key=lambda row: -row[0])]
    rows = [(alias, size, f"{footprint:g} GB") for footprint, alias, size in ordered]

    notes = {0: "best fit for this Mac", len(rows) - 1: "smallest, quickest to try"}
    if len(rows) == 1:
        notes = {0: "fits this Mac"}
    width = max(len("Alias"), *(len(alias) for alias, _, _ in rows)) + 2
    lines = [
        "",
        f"  Recommended for this {ram_gb:g} GB Mac",
        "",
        f"  {'Alias':<{width}} {'Download':<10} {'Memory':<9} Note",
    ]
    for index, (alias, size, memory) in enumerate(rows):
        lines.append(
            f"  {alias:<{width}} {size:<10} {memory:<9} {notes.get(index, '')}".rstrip()
        )
    lines += [
        "",
        start_hint or f"  Start one:   rapid-mlx chat {rows[0][0]}",
        "  All models:  rapid-mlx models --all    (or --search TERM)",
    ]
    return lines
