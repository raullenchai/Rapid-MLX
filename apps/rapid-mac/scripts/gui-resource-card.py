#!/usr/bin/env python3
"""Assert menu-card AX evidence, scoped to each control and its descendants."""

import json
import math
import sys
from pathlib import Path

PREFIX = "MenuBar.Resources."


def validate(payload, state, physical_bytes):
    assert payload.get("success") is True, "AX dump failed"
    data = payload["data"]
    assert data["walk"]["complete"] is True, "incomplete AX walk"
    elements = data["ui_elements"]

    def scope(identifier, *, row=False):
        indexes = [
            i for i, e in enumerate(elements) if e.get("identifier") == identifier
        ]
        assert indexes, f"missing {identifier}"
        if not row:
            assert len(indexes) == 1, f"expected one {identifier}"
        start = indexes[0]
        end = start + 1
        # A contained row owns its descendants. Some macOS SwiftUI versions
        # flatten it into siblings inheriting the same ID, including its button.
        # Accept one contiguous run, never merge a separate occurrence elsewhere.
        while end < len(elements) and (
            elements[end]["depth"] > elements[start]["depth"]
            or (
                row
                and elements[end]["depth"] == elements[start]["depth"]
                and elements[end].get("identifier") == identifier
            )
        ):
            end += 1
        assert indexes[-1] < end, f"discontiguous {identifier}"
        return elements[start:end]

    def text(identifier):
        return " ".join(
            str(e.get(key, ""))
            for e in scope(identifier, row=identifier.startswith(PREFIX + "Model."))
            for key in ("title", "description", "value")
        )

    def enabled(identifier, expected):
        assert scope(identifier)[0].get("enabled") is expected, identifier

    def row_unload_enabled(alias, expected):
        buttons = [
            e
            for e in scope(PREFIX + "Model." + alias, row=True)
            if e.get("role") == "AXButton"
        ]
        assert len(buttons) == 1, f"expected one unload button in {alias}"
        assert buttons[0].get("enabled") is expected, f"unload enabled in {alias}"

    rows = {
        e.get("identifier")
        for e in elements
        if str(e.get("identifier", "")).startswith(PREFIX + "Model.")
    }
    expected = set() if state == "idle" else {PREFIX + "Model.fake-alias"}
    if state == "two":
        expected.add(PREFIX + "Model.fake-evictable-alias")
    assert rows == expected, f"wrong model rows: {rows}"
    physical = f"{physical_bytes / 1e9:.1f} GB"
    if state == "idle":
        # Nothing in memory collapses to one compact row: no meter, no
        # activity label, no unload button.
        for gone in ("Activity", "Meter", "UnloadAll"):
            assert not any(e.get("identifier") == PREFIX + gone for e in elements), (
                f"{gone} must be absent when nothing is in memory"
            )
        memory = text(PREFIX + "Memory")
        assert "No models in memory" in memory, "empty copy missing"
        assert f"{physical} RAM" in memory, "incorrect physical memory"
        return
    used = {"one": "2.5", "two": "3.5"}[state]
    memory = f"{used} GB of {physical}"
    assert memory in text(PREFIX + "Memory"), "incorrect used/physical memory"
    action = "Unload model" if state == "one" else "Unload all models"
    assert f"{action} and free {used} GB" in text(PREFIX + "UnloadAll"), (
        "incorrect unload-all memory"
    )
    # Native progress indicators expose a numeric AXValue, even when SwiftUI
    # supplies a spoken memory label. Check the fill against its native range.
    meter = scope(PREFIX + "Meter")[0]
    value, minimum, maximum = (
        meter.get(key) for key in ("value", "min_value", "max_value")
    )
    assert all(
        type(v) in (int, float) and math.isfinite(v) for v in (value, minimum, maximum)
    ), "missing numeric meter range"
    assert minimum <= value <= maximum and maximum > minimum, "invalid meter range"
    expected_fraction = min(1, float(used) * 1e9 / physical_bytes)
    assert math.isclose(
        (value - minimum) / (maximum - minimum), expected_fraction, abs_tol=1e-6
    ), "incorrect meter memory"
    assert "Generating" in text(PREFIX + "Activity")
    assert "42.5 tok/s" in text(PREFIX + "Activity")
    assert "fake-alias" in text(PREFIX + "Model.fake-alias")
    assert "2.5 GB" in text(PREFIX + "Model.fake-alias")
    row_unload_enabled("fake-alias", False)
    if state == "two":
        assert "fake-evictable-alias" in text(PREFIX + "Model.fake-evictable-alias")
        assert "1.0 GB" in text(PREFIX + "Model.fake-evictable-alias")
        row_unload_enabled("fake-evictable-alias", True)
    enabled(PREFIX + "UnloadAll", False)


if __name__ == "__main__":
    try:
        validate(
            json.loads(Path(sys.argv[1]).read_text()), sys.argv[2], int(sys.argv[3])
        )
    except (AssertionError, KeyError, ValueError) as error:
        sys.exit(str(error) or "resource card assertion failed")
