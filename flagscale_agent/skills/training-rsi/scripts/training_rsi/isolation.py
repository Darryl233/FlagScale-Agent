"""Local, experiment-scoped FlagScale state for the TrainingRSI controller."""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

from .task import require

_ENV_LOCK = RLock()
_INHERITED = (
    "FLAGSCALE_SESSION_ROOT",
    "FLAGSCALE_SESSION_ID",
    "FLAGSCALE_RESUME_PATH",
    "FLAGSCALE_TASK_ID",
    "FLAGSCALE_TASK_DEPTH",
    "FLAGSCALE_TASK_ROLE",
    "FLAGSCALE_PARENT_TRACE",
    "FLAGSCALE_CONTRACT_PATH",
    "FLAGSCALE_OUTPUT_DIR",
)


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


@contextmanager
def isolated(root: Path):
    """Use one local store across retries, never another experiment's worker identity.

    Call on the controller thread. Native dispatch inherits this environment in
    its local subprocesses. The original model config is referenced only by
    path, never copied into an experiment, contract or remote training job.
    """
    root = root.resolve()
    with _ENV_LOCK:
        original = Path(os.environ.get("FLAGSCALE_HOME") or Path.home() / ".flagscale")
        config = Path(os.environ.get("FLAGSCALE_AGENT_CONFIG") or original / "agent.yaml")
        home, ledger, tmp = (local_path(root, root / n) for n in (".flagscale", "ledger", "tmp"))
        # The native worker opens these descendants itself. Check them before
        # a resume can follow an old home or session link (including worker.log).
        for path in (
            home / "agent_memory",
            home / "proposals",
            home / "sessions",
            root / "agents/subagents",
        ):
            local_path(root, path)
        for path in (home, ledger, tmp):
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
        updates = {
            "FLAGSCALE_HOME": str(home),
            "FLAGSCALE_TASKS_DIR": str(ledger),
            "FLAGSCALE_AGENT_CONFIG": str(config.absolute()),
            "TMPDIR": str(tmp),
            "TMP": str(tmp),
            "TEMP": str(tmp),
        }
        old = {k: os.environ.get(k) for k in (*updates, *_INHERITED)}
        previous_tmp = tempfile.tempdir
        try:
            for key in _INHERITED:
                os.environ.pop(key, None)
            os.environ.update(updates)
            # tempfile caches the process default even when TMPDIR changes.
            tempfile.tempdir = str(tmp)
            yield
        finally:
            tempfile.tempdir = previous_tmp
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
