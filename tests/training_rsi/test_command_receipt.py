"""The standalone receipt helper observes one process, with no scheduling policy."""

import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest


@pytest.mark.parametrize("code", [0, 23])
def test_exact_argv_exit_and_no_reuse(tool, tmp_path, code):
    root = tmp_path / "node"
    command = [sys.executable, "-c", "import sys; print(sys.argv[1]); sys.exit(%d)" % code,
               "two words; $UNEXPANDED"]
    tool("command_receipt", root, "trial-1", "--", *command, code=code)
    request = json.loads((root / "request.json").read_text())
    assert request["job"] == "trial-1"
    assert request["argv_sha256"] == hashlib.sha256(b"\0".join(map(os.fsencode, command))).hexdigest()
    assert json.loads((root / "process.json").read_text())["pid"] != request["wrapper_pid"]
    assert json.loads((root / "exit.json").read_text())["returncode"] == code
    tool("command_receipt", root, "different", sys.executable, "-c", "print(5)", code=1)
    assert (root / "output.log").read_text() == command[-1] + "\n"


def test_missing_executable_does_not_forge_exit(tool, tmp_path):
    root = tmp_path / "failed"
    tool("command_receipt", root, "trial", tmp_path / "missing", code=1)
    assert json.loads((root / "error.json").read_text())["errno"]
    assert not (root / "exit.json").exists()
    assert not (root / "process.json").exists()


def test_shared_parent_allows_distinct_nodes_and_only_one_duplicate(module, tmp_path):
    run = module("command_receipt").run
    shared = tmp_path / "shared"
    shared.mkdir()
    launches = [(0, "one"), (1, "two"), (2, "three"), (1, "retry")]
    ready = Barrier(len(launches))

    def submit(item):
        node, label = item
        ready.wait(timeout=10)
        try:
            code = run(
                shared / str(node), label,
                [sys.executable, "-c", "import sys; print(sys.argv[1])", label],
            )
        except FileExistsError:
            return None
        assert code == 0
        return node, label

    with ThreadPoolExecutor(max_workers=len(launches)) as pool:
        results = list(pool.map(submit, launches))
    assert results.count(None) == 1
    winners = dict(item for item in results if item is not None)
    assert set(winners) == {0, 1, 2}
    for node, label in winners.items():
        path = shared / str(node)
        assert json.loads((path / "request.json").read_text())["job"] == label
        assert (path / "output.log").read_text().strip() == label
        assert json.loads((path / "exit.json").read_text())["returncode"] == 0


def test_proc_identity_with_unusual_comm(module, tmp_path):
    receipt = module("command_receipt")
    (tmp_path / "sys/kernel/random").mkdir(parents=True)
    (tmp_path / "sys/kernel/random/boot_id").write_text("boot-a\n")
    p = tmp_path / "57"
    (p / "ns").mkdir(parents=True)
    (p / "ns/pid").symlink_to("pid:[4321]")
    (p / "stat").write_text("57 (a ) b) S " + "0 " * 18 + "2456 99\n")
    assert receipt.process_identity(57, tmp_path) == {
        "pid": 57, "boot_id": "boot-a", "pid_namespace": "pid:[4321]", "start_ticks": 2456,
    }
    assert "identity_error" in receipt.process_identity(58, tmp_path)
