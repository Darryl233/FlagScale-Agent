"""Pure projection over synthetic public probe fields. No transport, GPU or ledger."""

import copy
import json

import pytest


def ok(stdout):
    return dict(returncode=0, stdout=stdout, stderr="redact-this")


def endpoint(stamp=0):
    return dict(
        sampled_ns=stamp,
        devices=ok(
            "index, uuid, memory.used [MiB], utilization.gpu [%], name, memory.total [MiB], driver_version\n"
            "0, gpu-a, 0 MiB, 0 %, card, 42 MiB, 123.4\n"
            "1, gpu-b, [N/A], [N/A], card, 42 MiB, 123.4\n"
        ),
        compute=ok(
            "gpu_uuid, pid, used_gpu_memory [MiB], process_name\ngpu-a, 9, 0 MiB, redact-this\n"
        ),
        topology=ok("redact-this"),
        rdma={"/sys/class/infiniband/redact-this": "4: ACTIVE"},
    )


def test_inside_stat_reads_only_container_filesystem_counters(module, monkeypatch):
    from types import SimpleNamespace

    query = module("probe_devices")
    view = module("probe_view")
    calls = []

    def fake(*args):
        calls.append(args)
        if "stat" in args:
            return ok("4096 33554432 75488 32768 0\n")
        return ok("{}")

    monkeypatch.setitem(query.probe.__globals__, "query", fake)
    args = SimpleNamespace(container="mine", inside=False, nvidia=False, nvlink=False, rdma=False)
    assert "inside" not in query.probe(args)
    assert not any("stat" in cmd for cmd in calls)
    args.inside = True
    sample = query.probe(args)
    assert [cmd for cmd in calls if "stat" in cmd] == [
        ("docker", "exec", "mine", "stat", "-f", "-c", "%S %b %a %c %d", "/dev/shm")
    ]
    expected = dict(
        total_bytes=128 * 1024**3, available_bytes=301952 * 1024, total_inodes=32768, free_inodes=0
    )
    assert view.summarize(sample)[0]["inside"]["shm"] == expected
    assert view.series({"probe/mine@1": sample})["samples"][0]["inside"]["shm"] == expected
    sample["inside"]["shm_stat"] = ok("4096 33554432 0 0 0\n")
    zero = view.summarize(sample)[0]["inside"]["shm"]
    assert zero["available_bytes"] == 0 and zero["free_inodes"] is None


@pytest.mark.parametrize(
    "raw",
    [
        {"error": "missing stat"},
        dict(ok("4096 100 10 20 2"), returncode=1),
        ok("4096 10 11 20 2"),
        ok("4096 10 10 20 22"),
        ok("4096 10 10 20 2\nredact-this"),
        ok("4096 10 -1 20 2"),
    ],
)
def test_unreadable_shm_is_unknown_without_discarding_gpu_facts(module, raw):
    view = module("probe_view")
    sample = dict(endpoint(), shm_stat=raw)
    result = view.view(sample)
    assert result["shm"] is None and not result["errors"] and result["devices"]
    compact = view.series({"probe/test@1": {"inside": sample}})
    assert compact["samples"][0]["inside"]["shm"] is None
    assert "redact-this" not in json.dumps(compact)


def test_version_order_and_process_identity_per_sample(module):
    series = module("probe_view").series
    first = dict(endpoint(124), host="outer")
    second = dict(
        endpoint(122),
        host="outer",
        compute=ok("gpu_uuid, pid\n"),
        inside=dict(
            endpoint(456),
            hostname=ok("inner\n"),
            devices=ok("index, uuid, memory.used [MiB]\n1, gpu-a, 15 MiB\n0, gpu-c, 2 MiB\n"),
            compute=ok("gpu_uuid, pid, used_memory [MiB]\ngpu-c, 1, 2 MiB\n"),
        ),
    )
    data = {
        "probe/a@2": {"samples": [first, second]},
        "probe/a@1": dict(endpoint(42), host="another"),
    }
    before = copy.deepcopy(data)
    out = series(data)
    assert data == before
    assert out["uuids"] == ["gpu-a", "gpu-b", "gpu-c"]
    assert out["models"] == [["card", 42, "123.4"]]
    a, b, c = out["samples"]
    assert [r["ref"] for r in (a, b, c)] == ["probe/a@2", "probe/a@2", "probe/a@1"]
    assert [r["path"] for r in (a, b, c)] == [["samples", 0], ["samples", 1], []]
    assert [r["probe_endpoint"]["sampled_ns"] for r in (a, b, c)] == [124, 122, 42]
    assert a["probe_endpoint"]["devices"] == [[0, 0, 0, 0, 0], [1, 1, None, None, 0]]
    assert a["probe_endpoint"]["processes"] == [[0, 9, 0]]
    assert b["probe_endpoint"]["processes"] == []
    assert a["inside"] is None and a["container"] is None
    inside = b["inside"]
    assert inside["hostname"] == "inner" and inside["sampled_ns"] == 456
    assert inside["devices"] == [[0, 1, 15, None, None], [2, 0, 2, None, None]]
    assert inside["processes"] == [[2, 1, 2]]
    assert "redact-this" not in json.dumps(out)


def test_missing_empty_failed_and_unreadable_are_not_idle(module):
    series = module("probe_view").series
    failed = dict(returncode=1, stderr="redact-this")
    data = {
        "probe/a@1": {
            "samples": [
                dict(host="host", devices=failed, compute=failed, topology=failed, rdma={}),
                dict(
                    devices=ok("uuid\na\na\n"),
                    compute=ok("gpu_uuid,pid\na,redact-this"),
                    nvlink=ok(""),
                    rdma={"/sys/redact-this": {"error": "redact-this"}},
                    container=ok("redact-this"),
                ),
                dict(endpoint(), rdma=ok("recorded"), nvlink=ok("redact-this")),
            ]
        },
        "probe/b@1": {"samples": []},
    }
    out = series(data)
    a, b, c = out["samples"]
    for row in (a, b):
        assert row["probe_endpoint"]["devices"] is None
        assert row["probe_endpoint"]["processes"] is None
        assert row["container"] is None
    assert a["probe_endpoint"]["raw"] == dict(topology="error", nvlink="missing", rdma="empty")
    assert b["probe_endpoint"]["raw"] == dict(topology="missing", nvlink="empty", rdma="partial")
    assert c["probe_endpoint"]["raw"] == dict(
        topology="recorded", nvlink="recorded", rdma="recorded"
    )
    assert out["empty_refs"] == ["probe/b@1"]
    assert "redact-this" not in json.dumps(out)
    assert "idle" not in json.dumps(out)


def test_redact_mounts_commands_and_unrelated_fields_without_collapsing_restrictions(module):
    series = module("probe_view").series
    docker = dict(
        id="container-a",
        image="sha256:abcd",
        privileged=False,
        running=True,
        network_mode="host",
        ipc_mode="private",
        shm_size_bytes=0,
        Cmd=["redact-this"],
        Env=["redact-this"],
        ulimits=[{"Name": "memlock", "Soft": -1, "Hard": -1, "note": "redact-this"}],
        mounts=[
            {"Source": "/redact-this/a", "Destination": "/redact-this/a", "RW": False},
            {"Source": "/redact-this/b", "Destination": "/redact-this/c", "RW": True},
            {},
        ],
    )
    sample = dict(host="outer", container=ok(json.dumps(docker)))
    changed = dict(sample, container=ok(json.dumps(dict(docker, shm_size_bytes=1024))))
    out = series({"probe/check@1": {"samples": [sample, sample, changed]}})
    assert [row["container"] for row in out["samples"]] == [0, 0, 1]
    c, d = out["containers"]
    assert c["shm_size_bytes"] == 0 and d["shm_size_bytes"] == 1024
    assert c["privileged"] is False and c["running"] is True
    assert c["ulimits"] == [{"name": "memlock", "soft": -1, "hard": -1}]
    assert [m["rw"] for m in c["mounts"]] == [False, True, None]
    assert [m["same_path"] for m in c["mounts"]] == [True, False, None]
    assert "redact-this" not in json.dumps(out)


@pytest.mark.parametrize(
    "invalid", [{}, {"probe/a": {}}, {"probe/a@0": {}}, {"probe/a@1": {"samples": "oops"}}]
)
def test_reject_bad_series_inputs(module, invalid):
    with pytest.raises(ValueError):
        module("probe_view").series(invalid)


def test_malformed_optional_fields_do_not_become_observations(module):
    docker = {
        "privileged": "false",
        "running": 0,
        "shm_size_bytes": "0",
        "image": {"raw": "redact-this"},
        "ulimits": [{"Name": "memlock", "Soft": "redact-this", "Hard": 0}],
    }
    raw = {
        "host": "node /redact-this",
        "sampled_ns": False,
        "container": ok(json.dumps(docker)),
        "topology": {"stdout": "redact-this"},
        "compute": ok("gpu_uuid, pid\nGPU-a, 3²\n"),
    }
    result = module("probe_view").series({"probe/test@1": raw})
    endpoint = result["samples"][0]["probe_endpoint"]
    assert endpoint["processes"] is None and endpoint["raw"]["topology"] == "error"
    assert endpoint["hostname"] is None and endpoint["sampled_ns"] is None
    c = result["containers"][0]
    assert c["privileged"] is None and c["running"] is None and c["shm_size_bytes"] is None
    assert c["ulimits"] == [{"name": "memlock", "soft": None, "hard": 0}]
    assert "redact-this" not in json.dumps(result)
