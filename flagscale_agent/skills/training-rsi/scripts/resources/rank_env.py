"""Start Python with private per-process Triton, Inductor, XDG caches and a short TMPDIR.

Run inside each rank: python rank_env.py --root /existing/run -- -m package.entry ...
Probe first with the same prefix followed by loader_ipc.py --root /existing/run ...
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path


def private_environment(root: Path) -> dict[str, str]:
    """Allocate a fresh private leaf even when two nodes have the same LOCAL_RANK."""
    if not root.is_absolute() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("provide an absolute, existing run directory without symlinks")
    # Keep TMPDIR at the leaf itself. multiprocessing adds pymp-*/listener-*.
    leaf = Path(tempfile.mkdtemp(prefix="", dir=root))
    env = {"TMPDIR": str(leaf)}
    for key, name in (
        ("TRITON_CACHE_DIR", "triton"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("XDG_CACHE_HOME", "xdg"),
    ):
        directory = leaf / name
        directory.mkdir(mode=0o700)
        env[key] = str(directory)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("python_args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    if options.python_args[:1] != ["--"] or len(options.python_args) < 2:
        parser.error("expected -- followed by Python arguments")
    try:
        env = private_environment(options.root)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    # Preserve PID, process group, exit status, working directory and literal argv.
    # A fresh interpreter also avoids reusing a previously cached tempfile.tempdir.
    os.execve(sys.executable, [sys.executable, *options.python_args[1:]], {**os.environ, **env})


if __name__ == "__main__":
    main()
