"""Physical IDs stay exclusive even across separate agent homes."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest


def test_lease_ownership_and_atomicity(tool, tmp_path):
    def claim(verb, who, *ids, code=0):
        out = tool(
            "device_lease",
            verb,
            "--directory",
            tmp_path,
            "--owner",
            who,
            *ids,
            env={"FLAGSCALE_HOME": str(tmp_path / who)},
            code=code,
        )
        return json.loads(out) if not code else out

    assert claim("acquire", "first", "g1", "g2") == {"g1": "owned", "g2": "owned"}
    claim("acquire", "first", "g2", "g1")
    claim("acquire", "first", "g1", code=2)
    claim("acquire", "second", "g3", "g1", code=2)
    claim("release", "first", "g2", code=2)
    claim("release", "second", "g1", "g2", code=2)
    assert claim("show", "second", "g1", "g2", "g3") == {"g1": "busy", "g2": "busy", "g3": "free"}
    claim("release", "first", "g1", "g2")
    claim("acquire", "second", "g1")
    claim("release", "first", "g1", "g2", code=2)
    assert claim("show", "second", "g1") == {"g1": "owned"}


def test_only_one_concurrent_owner(module, tmp_path):
    pool = module("device_lease")

    def attempt(i):
        try:
            pool.lease(tmp_path, ["shared", f"id-{i}"], f"owner-{i}", "acquire")
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=8) as workers:
        assert sum(workers.map(attempt, range(8))) == 1


@pytest.mark.parametrize("damaged", [False, True])
def test_old_lock_preserved_and_conflict_blocks_acquisition(tmp_path, module, damaged):
    pool = module("device_lease")
    pool.LOCK_DIR.mkdir(parents=True)
    legacy = pool.LOCK_DIR / "previous.sqlite"
    if damaged:
        legacy.write_text("damaged")
    else:
        with closing(sqlite3.connect(legacy)) as db, db:
            db.execute("CREATE TABLE leases(gpu TEXT PRIMARY KEY,root TEXT,owner TEXT)")
            db.execute("INSERT INTO leases VALUES('g1','old','running')")
    before = legacy.read_bytes()
    with pytest.raises(ValueError, match="older"):
        pool.lease(tmp_path, ["g1"], "current", "acquire")
    assert before == legacy.read_bytes()


def test_probe_only_selected_container_and_partial_smi_failure(tmp_path, tool):
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    docker.chmod(0o700)
    facts = json.loads(
        tool("probe_devices", "--nvidia", "--container", "mine", env={"PATH": str(tmp_path)})
    )
    assert "error" in facts["devices"]
    args = facts["container"]["stdout"].splitlines()
    assert args[:3] == ["container", "inspect", "--format"]
    assert args[-1] == "mine" and "Env" not in args[3] and "Mounts" in args[3]
    tool("probe_devices", "--container", "x;date", code=2)
