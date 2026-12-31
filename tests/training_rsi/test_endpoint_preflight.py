"""Local Python stdin transports exercise pre-dispatch checks without SSH."""

import socket
import sys

import pytest

from .test_native import LEASE, call as call
from .test_runtime import rt as rt
from flagscale_agent.react.training import endpoints


def job(directory):
    return dict(
        expected_host=socket.gethostname(),
        directory=str(directory),
        transport=[sys.executable, "-I", "-B", "-"],
        argv=[sys.executable, "-c", "open('child-ran', 'x').close()"],
    )


@pytest.mark.parametrize(
    "case, diagnostic",
    [
        ("missing", "parent"),
        ("parent_file", "parent"),
        ("parent_link", "symlink"),
        ("occupied", "already exists"),
        ("dangling", "already exists"),
    ],
)
def test_invalid_endpoint_prevents_group_reservation_and_launch(
    call, rt, tmp_path, case, diagnostic
):
    parent = tmp_path / "remote parent"
    target = parent / "a 'quoted' target"
    if case == "parent_file":
        parent.touch()
    elif case == "parent_link":
        parent.symlink_to(tmp_path, target_is_directory=True)
    elif case == "occupied":
        target.mkdir(parents=True)
    elif case == "dangling":
        parent.mkdir()
        target.symlink_to(tmp_path / "absent")
    jobs = {"left": job(tmp_path / "free"), "right": job(target)}
    call("experiment", "acquire", **LEASE)
    message = call("experiment", "submit", id="both", jobs=jobs, error="right:", **LEASE)
    assert diagnostic in message and str(parent) in message
    assert not rt.store.history("attempt/both")
    assert not (tmp_path / "free").exists() and not (tmp_path / "child-ran").exists()
    if case == "missing":
        assert not parent.exists()
    if case == "dangling":
        assert target.is_symlink()
    call("experiment", "release", **LEASE)


def test_host_identity_precedes_metadata_and_uses_one_transport(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    target = parent / "leaf"
    audit = tmp_path / "calls"
    shim = tmp_path / "audit.py"
    shim.write_text(f"""
import os, sys
log = open({str(audit)!r}, "a")
print("request", file=log)
original = os.lstat
def observe(path, *a, **kw):
    if str(path) in ({str(parent)!r}, {str(target)!r}):
        print(os.path.basename(path), file=log)
    return original(path, *a, **kw)
os.lstat = observe
exec(sys.stdin.read())
""")
    request = job(target)
    request["transport"] = [sys.executable, "-I", "-B", str(shim), "-"]
    traversal = dict(request, directory=str(parent / ".." / "other"))
    with pytest.raises(ValueError, match="traversal"):
        endpoints.verify_hosts({"bad": traversal}, {})
    assert not audit.exists()
    wrong = dict(request, expected_host="wrong-" + socket.gethostname())
    with pytest.raises(ValueError, match="expected_host"):
        endpoints.verify_hosts({"bad": wrong}, {})
    assert audit.read_text().splitlines() == ["request"]
    endpoints.verify_hosts({"ok": request}, {})
    assert audit.read_text().splitlines() == ["request", "request", "parent", "leaf"]
    assert not target.exists()


def test_unpinned_transport_is_untouched_and_collect_reads_existing_directory(tmp_path):
    request = job(tmp_path / "remote")
    endpoints.verify_hosts({"unbound": {"transport": ["unused", "-"], "directory": "/unused"}}, {})
    endpoints.verify_hosts({"local": {"expected_host": socket.gethostname()}}, {})
    jobs = {"node": request}
    endpoints.verify_hosts(jobs, {})
    first = endpoints.batch(tmp_path, "once", jobs, {})
    assert first["node"]["exit_code"] == 0
    assert (tmp_path / "child-ran").exists()
    recovered = tmp_path / "recovered"
    recovered.mkdir()
    assert endpoints.batch(recovered, "once", jobs, {}, collect=True) == first
    assert not (recovered / "child-ran").exists()
