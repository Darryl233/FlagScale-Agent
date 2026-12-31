"""Exercise failures around the point where a transport might have launched a child."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from .test_native import LEASE, call as call
from .test_runtime import rt as rt
from flagscale_agent.react.training import endpoints
from flagscale_agent.react.training.runtime import preview
from flagscale_agent.react.training.store import records


def test_external_writer_preserves_native_authorship_and_manual_observations(rt, tmp_path):
    store = rt.store
    stage = dict(kind="progress", id="job", data={"stage": "starting"})
    end = dict(kind="settled", id="job", data={"receipts": {}})

    def post(path, writer, rows):
        return subprocess.run(
            [
                sys.executable,
                records.__file__,
                "--db",
                str(path),
                "--task",
                store.task,
                "append",
                "--author",
                writer,
                "--write-id",
                "work",
            ],
            input=json.dumps(rows),
            text=True,
            capture_output=True,
        )

    for author, rows in (("observer", end), ("runtime", stage), ("custom", [stage, end])):
        result = post(store.path, author, rows)
        assert result.returncode and "reserved" in result.stderr
    assert not store.history("settled/job") and not store.history("progress/job")
    assert post(store.path, "custom", stage).returncode == 0
    assert store.lookup("progress/job@1")["author"] == "custom"
    independent = tmp_path / "independent"
    records.create(independent, store.task)
    assert post(independent, "observer", end).returncode == 0


def test_identity_uses_only_recorded_job_and_authorized_actor(call, rt, monkeypatch):
    observed = []
    job = remote(rt.store.root / "remote")
    rt.store.record("workerA", "attempt", "active", {"jobs": {"a": job}})

    def inspect(root, name, node, bound, env):
        observed.append((root, name, node, bound))
        return {"status": "unknown"}

    monkeypatch.setattr(endpoints, "inspect_identity", inspect)
    args = dict(id="active", endpoint="a")
    call("experiment", "identity", **args, transport=["bash"], error="only id")
    call("experiment", "identity", id="active", endpoint="b", error="registered")
    rt.actor = "workerB"
    call("experiment", "identity", **args, error="submitting worker")
    assert not observed
    rt.actor = "workerA"
    assert call("experiment", "identity", **args)["status"] == "unknown"
    rt.actor = "main"
    assert call("experiment", "identity", **args)["status"] == "unknown"
    assert observed == [(rt.store.root, "active", "a", job)] * 2


def remote(path):
    return dict(
        argv=[sys.executable, "-c", "open('once', 'x').close(); print('real')"],
        transport=[sys.executable, "-B", "-"],
        directory=str(path),
    )


def test_unpinned_missing_parent_is_attested_before_child(call, rt, tmp_path):
    """An absent parent after preflight is different from a dropped connection."""
    call("experiment", "acquire", **LEASE)
    job = remote(tmp_path / "missing" / "new")
    call("experiment", "submit", jobs={"a": job}, id="missing", **LEASE)
    status = call("experiment", "wait", id="missing", seconds=10)
    r = status["settled"]["receipts"]["a"]
    event = preview(rt.store.lookup("settled/missing@1"))[-1]
    assert event["launch_failures"]["a"]["failure_stage"] == "receipt_directory"
    assert (r["exit_code"], r["failure_stage"], r["child_spawned"]) == (
        125,
        "receipt_directory",
        False,
    )
    assert not (tmp_path / "missing").exists() and not Path("once").exists()
    assert not Path(r["path"]).with_name("output.log").read_bytes()
    assert "observation_lost" not in status
    call("experiment", "release", **LEASE)


def test_existing_directory_never_counts_as_no_start(call, rt, tmp_path):
    target = tmp_path / "older"
    target.mkdir()
    call("experiment", "acquire", **LEASE)
    call("experiment", "submit", jobs={"a": remote(target)}, id="stale", **LEASE)
    status = call("experiment", "wait", id="stale", seconds=10)
    assert "observation_lost" in status and "settled" not in status
    manual = Path("search/runs/stale/a/exit.json")
    manual.write_text(
        json.dumps(
            dict(
                attempt="stale",
                endpoint="a",
                terminal=True,
                exit_code=1,
                start_failed=True,
                receipt_provenance="inferred from a control log",
            )
        )
    )
    call("experiment", "collect", id="stale", error="missing or inconsistent")
    call(
        "research",
        "record",
        kind="settled",
        id="stale",
        data={"endpoints": {"a": str(manual)}},
        error="native jobs",
    )
    assert not rt.store.history("settled/stale")
    assert not Path("once").exists()
    call("experiment", "release", error="unsettled", **LEASE)


@pytest.mark.parametrize("change", ["none", "receipt", "log"])
def test_collect_reuses_only_endpoint_confirmed_results(call, rt, tmp_path, change):
    """Endpoint A has no remote spool. B starts but its transport drops the reply."""
    shim = tmp_path / "shim.py"
    shim.write_text("""import sys, subprocess
from pathlib import Path
result = subprocess.run([sys.executable, "-"], input=sys.stdin.buffer.read(), capture_output=True)
if not Path("dropped").exists():
    Path("dropped").touch()
    sys.exit(255)
sys.stdout.buffer.write(result.stdout)
""")
    a = remote(tmp_path / "missing" / "a")
    b = dict(remote(tmp_path / "b"), transport=[sys.executable, str(shim), "-"])
    call("experiment", "acquire", **LEASE)
    call("experiment", "submit", id="lost", jobs={"a": a, "b": b}, **LEASE)
    state = call("experiment", "wait", id="lost", seconds=10, until_settled=True)
    assert "observation_lost" in state and "settled" not in state
    verified = rt.store.lookup("process/lost@2")["data"]["confirmed_receipts"]
    assert set(verified) == {"a"}
    root = Path("search/runs/lost")
    # An unconfirmed local file must not suppress B's real terminal response.
    (root / "b" / "exit.json").write_text(
        json.dumps(dict(attempt="lost", endpoint="b", terminal=True, exit_code=33))
    )
    if change != "none":
        if change == "receipt":
            p = root / "a" / "exit.json"
            p.write_text(json.dumps(dict(json.loads(p.read_text()), exit_code=0)))
        else:
            (root / "a" / "output.log").write_text("changed")
        call("experiment", "collect", id="lost", error="missing or inconsistent")
        assert not rt.store.history("settled/lost")
        return
    call("experiment", "collect", id="lost")
    receipts = rt.store.lookup("settled/lost@1")["data"]["receipts"]
    assert receipts["a"]["failure_stage"] == "receipt_directory"
    assert receipts["b"]["exit_code"] == 0
    assert (root / "b" / "output.log").read_text() == "real\n"
    call("experiment", "release", **LEASE)
