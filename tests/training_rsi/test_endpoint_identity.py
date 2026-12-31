"""Only the direct child recorded by the selected endpoint may be inspected."""

import json
import os
import socket
import sys
import time

import pytest

from .test_native import LEASE, call as call
from .test_runtime import rt as rt
from flagscale_agent.react.training import endpoints

writer = endpoints.writer
HOST = socket.gethostname()
REQUEST = dict(attempt="test", endpoint="a", host=HOST, argv_sha256="d" * 64)
SAVED = dict(pid=1432, start_ticks=101, boot_id="abc", pid_namespace="pid:[1]")


def observation(path):
    return writer.inspect_identity(path, "test", "a", HOST, REQUEST["argv_sha256"])


@pytest.mark.parametrize(
    "change, status, reason",
    [
        ({}, "identity_match", None),
        ({"boot_id": "different"}, "unknown", "identity_mismatch"),
        ({"start_ticks": 111}, "unknown", "identity_mismatch"),
        ({"pid_namespace": "pid:[2]"}, "unknown", "identity_mismatch"),
        ({"pid_namespace": None}, "unknown", "incomplete_identity"),
        ({"identity_error": "unreadable"}, "unknown", "incomplete_identity"),
        ({"exited_hint": True}, "unknown", "child_not_running_no_exit_receipt"),
    ],
)
def test_exact_pid_and_identity_only(tmp_path, monkeypatch, change, status, reason):
    writer.publish(tmp_path, "request.json", REQUEST)
    writer.publish(tmp_path, "process.json", dict(SAVED, unrelated="private"))
    calls = []

    def sample(pid):
        calls.append(pid)
        return dict(SAVED, **change)

    monkeypatch.setattr(writer, "process_identity", sample)
    result = observation(tmp_path)
    assert calls == [SAVED["pid"]]
    assert result["status"] == status and result.get("reason") == reason
    assert "private" not in json.dumps(result) and "unknown" in result["scope"]


@pytest.mark.parametrize(
    "change",
    [{"host": "foreign"}, {"attempt": "other"}, {"endpoint": "b"}, {"argv_sha256": "e" * 64}],
)
def test_foreign_request_cannot_select_a_pid(tmp_path, monkeypatch, change):
    writer.publish(tmp_path, "request.json", dict(REQUEST, **change))
    writer.publish(tmp_path, "process.json", SAVED)
    monkeypatch.setattr(writer, "process_identity", lambda _: pytest.fail("read an unbound PID"))
    result = observation(tmp_path)
    assert result["status"] == "unknown" and "pid" not in result


def test_missing_incomplete_and_linked_receipts_are_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(writer, "process_identity", lambda _: pytest.fail("looked up a PID"))
    assert observation(tmp_path)["reason"] == "missing_request"
    writer.publish(tmp_path, "request.json", REQUEST)
    assert observation(tmp_path)["reason"] == "missing_process"
    for pid in (True, -1, "1432", "../another"):
        writer.publish(tmp_path, "process.json", dict(SAVED, pid=pid))
        assert observation(tmp_path)["reason"] == "incomplete_identity"
    writer.publish(tmp_path, "process.json", SAVED)
    (tmp_path / "exit.json").symlink_to("private")
    assert observation(tmp_path)["reason"] == "unreadable_exit"
    writer.publish(tmp_path, "exit.json", dict(REQUEST, terminal=True, exit_code=0, endpoint="b"))
    assert observation(tmp_path)["reason"] == "exit_mismatch"
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    assert observation(alias)["reason"] == "unreadable_directory"
    assert observation(tmp_path / ".." / tmp_path.name)["reason"] == "invalid_directory"


def test_static_request_only_on_bound_stdin_channel(tmp_path):
    shim = tmp_path / "channel.py"
    shim.write_text("""
import sys
source = sys.stdin.read()
assert 'sensitive-job-argument' not in source and 'Popen' not in source
assert 'cmdline' not in source and 'environ' not in source
exec(source)
""")
    job = dict(
        directory=str(tmp_path / "absent"),
        argv=["sensitive-job-argument"],
        transport=[sys.executable, "-I", "-B", str(shim), "-"],
        expected_host="different-" + HOST,
    )
    wrong = endpoints.inspect_identity(tmp_path, "test", "a", job, {})
    assert wrong["reason"] == "host_mismatch"
    job["expected_host"] = HOST
    assert (
        endpoints.inspect_identity(tmp_path, "test", "a", job, {})["reason"] == "missing_directory"
    )
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize(
    "reply",
    ["not json", {"status": "identity_match"}, dict(REQUEST, status="identity_match", pid=123)],
)
def test_unbound_transport_claims_are_unknown(tmp_path, reply):
    job = dict(
        directory=str(tmp_path / "unused"),
        argv=["not executed"],
        transport=[sys.executable, "-I", "-B", "-c", f"print({json.dumps(reply)!r})", "-"],
        expected_host=HOST,
    )
    result = endpoints.inspect_identity(tmp_path, "test", "a", job, {})
    assert result["status"] == "unknown" and result["reason"] == "invalid_response"
    assert "pid" not in result


@pytest.mark.parametrize("transport", [False, True])
def test_live_endpoint_probe_cannot_select_pid_or_relaunch(call, rt, tmp_path, transport):
    command = """
import time
from pathlib import Path
Path('invocations').open('a').write('one')
deadline = time.monotonic() + 12
while not Path('gate').exists() and time.monotonic() < deadline:
    time.sleep(0.02)
"""
    job = dict(argv=[sys.executable, "-B", "-c", command], expected_host=HOST)
    spool = tmp_path / "search/runs/test/a/local"
    if transport:
        spool = tmp_path / "stdin channel"
        job.update(directory=str(spool), transport=[sys.executable, "-I", "-B", "-"])
    call("experiment", "acquire", **LEASE)
    call("experiment", "submit", id="test", jobs={"a": job}, **LEASE)
    try:
        until = time.monotonic() + 6
        while not (spool / "process.json").exists() and time.monotonic() < until:
            time.sleep(0.02)
        saved = json.loads((spool / "process.json").read_text())
        before = {p.name: p.stat().st_mtime_ns for p in spool.iterdir()}
        result = call("experiment", "identity", id="test", endpoint="a")
        if "identity_error" in saved:
            assert result["status"] == "unknown"
        else:
            assert result["status"] == "identity_match" and result["pid"] == saved["pid"]
        call("experiment", "identity", id="test", endpoint="a", pid=os.getpid(), error="only id")
        call("experiment", "identity", id="test", endpoint="b", error="registered")
        assert {p.name: p.stat().st_mtime_ns for p in spool.iterdir()} == before
    finally:
        (tmp_path / "gate").touch()
        call("experiment", "wait", id="test", seconds=10)
    result = call("experiment", "identity", id="test", endpoint="a")
    assert result["status"] == "exit_recorded" and result["exit_code"] == 0
    assert (tmp_path / "invocations").read_text() == "one"
    call("experiment", "release", **LEASE)
