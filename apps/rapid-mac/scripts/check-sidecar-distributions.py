#!/usr/bin/env python3
"""Fail closed on incompatible or unlicensed distributions in the Desktop sidecar."""

from __future__ import annotations

import argparse
import json
from importlib import metadata
from pathlib import Path

SIDECAR_CONSTRAINTS_FILE = Path(__file__).with_name("sidecar-constraints.txt")
# Packages published without their license text, and the copy we ship for each.
NOTICES = {
    "logfire-api": "logfire-MIT.txt",
    "mflux": "mflux-MIT.txt",
    "pyobjc-core": "PyObjC-MIT.txt",
    "pyobjc-framework-applicationservices": "PyObjC-MIT.txt",
    "sentencepiece": "Apache-2.0.txt",
    "tokenizers": "Apache-2.0.txt",
}


def emit_constraints() -> str:
    """Return the canonical pip constraints used by release-shaped installs."""

    return SIDECAR_CONSTRAINTS_FILE.read_text()


def find_errors(site_packages: Path) -> list[str]:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    distributions = list(metadata.distributions(path=[str(site_packages)]))
    if not distributions:
        return [f"no installed distributions found in {site_packages}"]
    installed = {
        canonicalize_name(dist.metadata["Name"]): dist.version for dist in distributions
    }
    errors: list[str] = []
    for dist in distributions:
        owner = dist.metadata["Name"]
        for raw in dist.requires or ():
            requirement = Requirement(raw)
            if requirement.marker and not requirement.marker.evaluate():
                continue
            actual = installed.get(canonicalize_name(requirement.name))
            if actual is None or not requirement.specifier:
                continue
            if actual in requirement.specifier:
                continue
            if (
                canonicalize_name(owner) == "tensorfold"
                and requirement
                == Requirement('mlx>=0.32.2,<0.32.4; sys_platform == "darwin"')
                and _allows_stale_tensorfold_mlx_cap(dist, actual)
            ):
                continue
            errors.append(
                f"{owner} requires {requirement}, but bundled "
                f"{requirement.name}=={actual}"
            )
    return sorted(errors)


def find_missing_notices(site_packages: Path, notices: Path) -> list[str]:
    """Bundled packages whose license text is nowhere in the app."""
    from packaging.utils import canonicalize_name

    missing = []
    for info in sorted(site_packages.glob("*.dist-info")):
        if any(
            word in path.name.lower()
            for path in info.rglob("*")
            if path.is_file()
            for word in ("licen", "copying", "notice")
        ):
            continue
        name = canonicalize_name(info.name.removesuffix(".dist-info").rsplit("-", 1)[0])
        if name not in NOTICES or not (notices / NOTICES[name]).is_file():
            missing.append(name)
    return missing


def _allows_stale_tensorfold_mlx_cap(dist: metadata.Distribution, mlx: str) -> bool:
    from rapid_mlx.speculative import tensorfold_runtime as policy

    if (
        dist.version != policy.SUPPORTED_VERSION
        or mlx not in policy.SUPPORTED_MLX_VERSIONS
    ):
        return False
    try:
        raw = dist.read_text("direct_url.json")
        provenance = json.loads(raw) if raw else None
    except (OSError, ValueError):
        return False
    if (
        not isinstance(provenance, dict)
        or provenance.get("url") != policy.SUPPORTED_RUNTIME_URL
    ):
        return False
    vcs = provenance.get("vcs_info")
    # Keep the exception bound to the revision with the stale cap.
    return (
        isinstance(vcs, dict)
        and not {"dir_info", "archive_info", "subdirectory"}.intersection(provenance)
        and vcs.get("vcs") == "git"
        and vcs.get("commit_id")
        == policy.SUPPORTED_REVISION
        == "cb2ebf0540f42604e2759b2ddef497861e928248"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("site_packages", type=Path, nargs="?")
    parser.add_argument(
        "--emit-constraints",
        action="store_true",
        help="write the release-tested pip constraint set to stdout",
    )
    parser.add_argument(
        "--notices",
        type=Path,
        help="also require a license text for every package, here or in its metadata",
    )
    args = parser.parse_args()
    if args.emit_constraints:
        if args.site_packages is not None:
            parser.error("site_packages cannot be combined with --emit-constraints")
        print(emit_constraints(), end="")
        return 0
    if args.site_packages is None:
        parser.error("site_packages is required unless --emit-constraints is used")
    if not args.site_packages.is_dir():
        parser.error(f"site-packages directory does not exist: {args.site_packages}")
    errors = find_errors(args.site_packages)
    if errors:
        raise SystemExit(
            "incompatible bundled distributions:\n  " + "\n  ".join(errors)
        )
    missing = (
        find_missing_notices(args.site_packages, args.notices) if args.notices else []
    )
    if missing:
        raise SystemExit(
            "bundled without their license text (add it to licenses/ and NOTICES):\n  "
            + "\n  ".join(missing)
        )
    print("==> bundled distribution metadata constraints: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
