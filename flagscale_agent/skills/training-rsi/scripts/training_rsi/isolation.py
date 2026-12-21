"""Path checks for local experiment evidence and request files."""

from __future__ import annotations

from pathlib import Path

from .task import require


def local_path(root: Path, path: Path) -> Path:
    """Check before both opening an input and creating a private output."""
    path = path.absolute()
    require(
        path.is_relative_to(root) and path.resolve() == path and ".." not in path.parts,
        "path outside experiment or symlink",
    )
    return path


def evidence_file(root: Path, path: Path) -> Path:
    path = local_path(root, path)
    require(path.is_file() and path.stat().st_nlink == 1, "expected private evidence file")
    return path
