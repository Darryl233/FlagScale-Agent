"""Probe the actual Unix listener and CPU tensor transfer in a training rank's environment."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import tempfile
from multiprocessing.connection import Listener, arbitrary_address
from pathlib import Path


def _scope(root):
    if not root.is_absolute() or root.resolve() != root or not root.is_dir() or root == Path("/"):
        raise ValueError("expected an existing absolute run directory without symlinks")
    value = os.environ.get("TMPDIR")
    if not value:
        raise ValueError("TMPDIR is not set for the current rank")
    # Python converts a relative TMPDIR to an absolute path. Check the target
    # before asking multiprocessing to create its normal pymp-* subdirectory.
    path = Path(os.path.abspath(value))
    if ".." in Path(value).parts or path.resolve() != path or not path.is_relative_to(root):
        raise ValueError("TMPDIR is outside this run or contains a symlink")
    if not path.is_dir() or not os.access(path, os.W_OK | os.X_OK):
        raise ValueError("TMPDIR must already exist and be writable")
    if tempfile.tempdir is not None and Path(tempfile.gettempdir()).resolve() != path:
        raise ValueError("cached temporary directory differs from TMPDIR")
    if mp.current_process()._config.get("tempdir") is not None:
        raise ValueError("use a fresh process before multiprocessing caches its directory")
    return path


def _pack(samples):
    import torch

    return torch.tensor(
        [torch.utils.data.get_worker_info().id, *samples], dtype=torch.int64, device="cpu"
    )


def probe(root, workers, timeout, start_method=None):
    """Use zero workers for listener-only diagnostics. A positive count tests every worker."""
    if workers < 0 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("workers must be nonnegative and timeout positive")
    temp = _scope(Path(root))
    if Path(tempfile.gettempdir()) != temp:
        raise ValueError("Python selected a different temporary directory")
    context = mp.get_context(start_method)
    info = dict(
        tmpdir=os.environ["TMPDIR"],
        effective_directory=str(temp),
        workers=workers,
        start_method=context.get_start_method(),
        listener_bound=False,
        tensor_transfer=None,
    )
    address = arbitrary_address("AF_UNIX")
    if not Path(address).is_relative_to(temp):
        raise ValueError("listener outside the rank directory")
    info["listener_path_bytes"] = len(os.fsencode(address))
    try:
        with Listener(address=address, family="AF_UNIX"):
            info["listener_bound"] = True
        if workers:
            import torch

            loader = torch.utils.data.DataLoader(
                range(workers),
                batch_size=1,
                num_workers=workers,
                timeout=timeout,
                multiprocessing_context=context,
                collate_fn=_pack,
                pin_memory=False,
            )
            pairs = [row.tolist() for row in loader]
            info["tensor_transfer"] = sorted(row[0] for row in pairs) == list(range(workers)) and [
                row[1] for row in pairs
            ] == list(range(workers))
            if not info["tensor_transfer"]:
                raise ValueError("worker coverage or tensor content mismatch")
    except (ValueError, RuntimeError, ImportError, OSError) as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--timeout", type=float, required=True)
    p.add_argument("--start-method", choices=mp.get_all_start_methods())
    try:
        result = probe(**vars(p.parse_args()))
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps(result, ensure_ascii=False))
    sys.exit(int("error" in result))
