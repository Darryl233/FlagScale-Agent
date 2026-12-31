"""Graceful interruption of a local fixture must preserve its endpoint receipt."""

import hashlib
import json
import os
import signal
import socket
import sys
import time

import pytest

from .test_native import LEASE, call as call, rt as rt
from flagscale_agent.react.training import endpoints


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_interruption_preserves_isolated_receipt_and_collects_once(tmp_path):
    root = tmp_path / "search" / "runs" / "one" / "rank"
    job = dict(
        argv=[
            sys.executable,
            "-B",
            "-c",
            """
import os, signal
assert os.getpgrp() == os.getpid() == os.getsid(0)
assert os.getpgid(os.getppid()) != os.getpgrp()
print('child started', flush=True)
signal.signal(signal.SIGTERM, signal.SIG_DFL)
signal.raise_signal(signal.SIGTERM)
""",
        ]
    )
    first = endpoints.receive(tmp_path, "one", "rank", job, False, os.environ)
    assert first["exit_code"] == -signal.SIGTERM
    assert first["process"]["new_session"] is True
    assert first["terminal"] is True
    assert first["output_sha256"] == hashlib.sha256(b"child started\n").hexdigest()
    local = root / "local"
    assert json.loads((local / "exit.json").read_text()) == first
    before = (local / "request.json").stat().st_mtime_ns
    again = endpoints.receive(tmp_path, "one", "rank", job, True, os.environ)
    assert again == first and (local / "request.json").stat().st_mtime_ns == before


@pytest.mark.parametrize(
    "argv", [["ssh", "host", "train"], ["/bin/docker", "exec", "box", "train"]]
)
def test_stop_does_not_signal_a_proxy_even_when_identity_was_bound(tmp_path, argv):
    job = dict(argv=argv, transport=["python", "-"], directory="/unused", expected_host="node")
    with pytest.raises(ValueError, match="indirect job"):
        endpoints.request_stop(tmp_path, "test", "rank", job, {})
    assert not endpoints.client_only(dict(job, argv=["python", "-m", "run", "--label", "exec"]))


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
@pytest.mark.parametrize("transport", [False, True])
def test_bound_stop_then_verified_receipt_and_release(call, rt, tmp_path, transport):
    call("experiment", "acquire", **LEASE)
    job = dict(
        argv=[sys.executable, "-B", "-c", "import time; print('ready', flush=True);time.sleep(14)"]
    )
    spool = tmp_path / "search/runs/one/a/local"
    if transport:
        spool = tmp_path / "other"
        job.update(
            transport=[sys.executable, "-I", "-B", "-"],
            directory=str(spool),
            expected_host=socket.gethostname(),
        )
    call("experiment", "submit", id="one", jobs={"a": job}, **LEASE)
    end = time.monotonic() + 8
    while not (spool / "process.json").is_file() and time.monotonic() < end:
        time.sleep(0.03)
    assert (spool / "process.json").is_file()
    call("experiment", "stop", id="one", endpoint="b", error="registered")
    call("experiment", "stop", id="one", endpoint="a", pid=os.getpid(), error="only id")
    assert not list(spool.glob("stop-*"))
    result = call("experiment", "stop", id="one", endpoint="a")
    assert result["status"] == "requested"
    call("experiment", "wait", id="one", seconds=10, until_settled=True)
    receipt = rt.store.lookup("settled/one@1")["data"]["receipts"]["a"]
    assert receipt["exit_code"] == -signal.SIGTERM and receipt["stop_request"] == "sent_term"
    assert json.loads((spool / "exit.json").read_bytes())["exit_code"] == receipt["exit_code"]
    call("experiment", "stop", id="one", endpoint="a", error="already settled")
    call("experiment", "release", **LEASE)


def test_stop_request_is_idempotent_and_bound_to_one_writer(tmp_path):
    host = socket.gethostname()
    p = tmp_path / "attempt"
    p.mkdir()
    token = "3" * 32
    digest = "d" * 64
    info = dict(host=host, attempt="trial", endpoint="node", argv_sha256=digest, stop_token=token)
    (p / "request.json").write_text(json.dumps(info))
    (p / "process.json").write_text(json.dumps(dict(new_session=True)))
    other = tmp_path / "redirect"
    other.symlink_to(p, target_is_directory=True)
    for args in [
        (other, "trial", "node", host, digest),
        (p, "trial", "node", "wrong", digest),
        (p, "trial", "node", host, "a" * 64),
        (p, "trial", "else", host, digest),
    ]:
        with pytest.raises((ValueError, OSError)):
            endpoints.writer.request_stop(*args)
    assert not list(p.glob("stop-*"))
    for _ in range(2):
        assert endpoints.writer.request_stop(p, "trial", "node", host, digest) == "requested"
    assert list(p.glob("stop-*")) == [p / ("stop-" + token)]
