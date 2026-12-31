"""Exercise real local IPC in a disposable directory, never on the training machines."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from flagscale_agent.react.training.helpers import _installed


@pytest.fixture
def rank():
    with tempfile.TemporaryDirectory(dir=Path("/tmp").resolve()) as directory:
        yield Path(directory)


def run(root, tmp, workers=0):
    path = _installed()[1]["resources/loader_ipc.py"]
    return subprocess.run(
        [
            sys.executable,
            "-B",
            str(path),
            "--root",
            str(root),
            "--workers",
            str(workers),
            "--start-method",
            "spawn",
            "--timeout",
            "25",
        ],
        env=dict(os.environ, TMPDIR=tmp),
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_real_tmpdir_and_cpu_tensor_transfer(rank):
    pytest.importorskip("torch")
    (rank / "t").mkdir()
    proc = run(rank, "t", 2)
    result = json.loads(proc.stdout)
    if result.get("error", "").startswith("PermissionError:") and not result["listener_bound"]:
        pytest.skip("sandbox disallows local Unix listeners")
    assert proc.returncode == 0, (result, proc.stderr)
    assert result["effective_directory"] == str(rank / "t")
    assert result["listener_bound"] and result["tensor_transfer"]
    assert result["listener_path_bytes"] > len(os.fsencode(rank / "t"))


def test_real_address_contains_multiprocessing_subdirectory(rank):
    tmp = "a" * 120
    (rank / tmp).mkdir()
    proc = run(rank, tmp)
    assert proc.returncode != 0
    result = json.loads(proc.stdout)
    assert not result["listener_bound"] and result["tensor_transfer"] is None
    assert "AF_UNIX" in result["error"]
    assert result["listener_path_bytes"] > len(os.fsencode(rank / tmp))


def test_ipc_refuses_missing_or_redirected_tmpdir(rank):
    (rank / "other").symlink_to(rank.parent, target_is_directory=True)
    for value in ("other", "..", "missing", ""):
        proc = run(rank, value)
        assert proc.returncode != 0 and "TMPDIR" in proc.stderr


def isolated(root, *argv):
    helper = _installed()[1]["resources/rank_env.py"]
    return subprocess.run(
        [sys.executable, "-B", str(helper), "--root", str(root), "--", *argv],
        env=dict(os.environ, TMPDIR="/missing", LOCAL_RANK="0", TRITON_CACHE_DIR="/missing"),
        cwd=root.parent,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_private_rank_environment_survives_exec_and_repeated_local_rank(rank):
    # Keep the test module in the same disposable root as the generated caches.
    module = rank / "check.py"
    module.write_text(
        "import json, os, sys, tempfile\n"
        "keys = ('TMPDIR', 'TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'XDG_CACHE_HOME')\n"
        "assert sys.argv[1:] == ['x y', '--flag', '$(not-a-shell)']\n"
        "assert os.environ['LOCAL_RANK'] == '0'\n"
        "assert tempfile.gettempdir() == os.environ['TMPDIR']\n"
        "print(json.dumps([os.environ[k] for k in keys]))\n"
        "raise SystemExit(13)\n"
    )
    leaves = set()
    for _ in range(2):
        proc = isolated(rank, str(module), "x y", "--flag", "$(not-a-shell)")
        assert proc.returncode == 13, proc.stderr
        leaf, *caches = map(Path, json.loads(proc.stdout))
        assert leaf.parent == rank and leaf.stat().st_mode & 0o077 == 0
        assert len(set(caches)) == 3 and all(p.is_dir() and p.parent == leaf for p in caches)
        leaves.add(leaf)
    assert len(leaves) == 2


def test_rank_wrapper_runs_actual_socket_probe_under_short_and_long_roots(rank):
    helper = _installed()[1]["resources/loader_ipc.py"]
    for length in (61, 120):
        root = rank / ("a" * (length - len(os.fsencode(rank)) - 1))
        root.mkdir()
        proc = isolated(root, str(helper), "--root", str(root), "--workers", "0", "--timeout", "5")
        info = json.loads(proc.stdout)
        if info.get("error", "").startswith("PermissionError:"):
            pytest.skip("sandbox disallows local Unix listeners")
        assert Path(info["tmpdir"]).parent == root
        assert info["listener_bound"] == (length == 61)
        assert proc.returncode == int(length == 120)
        if length == 120:
            assert "AF_UNIX" in info["error"]


def test_rank_wrapper_rejects_symlinks_and_missing_argv(rank):
    link = rank / "redirect"
    link.symlink_to(rank, target_is_directory=True)
    assert isolated(link, "-m", "missing").returncode == 2
    assert isolated(rank).returncode == 2
    assert list(rank.iterdir()) == [link]
