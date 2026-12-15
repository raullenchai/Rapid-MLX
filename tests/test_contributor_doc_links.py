# SPDX-License-Identifier: Apache-2.0
"""Check repository-relative Markdown links in contributor documentation."""

import posixpath
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
DOCS = (
    ROOT / "AGENTS.md",
    ROOT / "CONTRIBUTING.md",
    ROOT / "docs/architecture.md",
    *sorted((ROOT / "docs/development").glob("*.md")),
    ROOT / "scripts/pr_validate/README.md",
)


def test_contributor_doc_links_resolve_to_tracked_paths():
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    files = {Path(name.decode()) for name in tracked.split(b"\0") if name}
    tracked_paths = files | {parent for file in files for parent in file.parents}
    markdown = MarkdownIt()
    broken = []
    for doc in DOCS:
        source = doc.relative_to(ROOT)
        for block in markdown.parse(doc.read_text(encoding="utf-8")):
            for token in block.children or ():
                destination = token.attrGet("href") or token.attrGet("src")
                if not destination:
                    continue
                url = urlsplit(destination)
                if url.scheme or url.netloc or not url.path:
                    continue
                path = unquote(url.path)
                relative = (
                    path.lstrip("/") if path.startswith("/") else source.parent / path
                )
                target = Path(posixpath.normpath(relative))
                if target not in tracked_paths or not (ROOT / target).exists():
                    broken.append(f"{source}:{block.map[0] + 1}: {destination}")
    assert not broken, "Broken or untracked Markdown links:\n" + "\n".join(broken)
