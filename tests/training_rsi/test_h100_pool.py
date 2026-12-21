"""CPU-only H100 probe transcripts and real local lease contention."""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from uuid import UUID

import pytest
from training_rsi.adapters import h100_pool as pool

SHARED = "/srv/synthetic-team"


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(pool, "LOCK_DIR", tmp_path / "leases")
    monkeypatch.setenv("TRAINING_RSI_STORAGE_ROOT", SHARED)


@pytest.fixture
def rig(monkeypatch):
    hosts = [f"10.8.1.{i}" for i in range(1, 9)]
    cluster = dict(
        world_size=32,
        gpus_per_node=8,
        capacity_gib=80,
        python="/opt/training/bin/python3",
        framework_root="/opt/framework",
        hosts=hosts,
        container="training-rsi-test",
        image_id="sha256:" + "a" * 64,
        work_dir=f"{SHARED}/job",
        inputs_dir=f"{SHARED}/inputs",
    )
    nodes = {}
    for i, host in enumerate(hosts):
        cid = f"{i:064x}"
        mounts = [
            dict(Type="bind", Source=path, Destination=path, RW=rw)
            for path, rw in [(cluster["inputs_dir"], False), (cluster["work_dir"], True)]
        ]
        mounts.append(dict(Type="bind", Source="/dev/null", Destination="/run/nvidia", RW=False))
        uuids = [f"GPU-{UUID(int=i * 8 + n)}" for n in range(8)]
        sample = [
            f"{n}, {gpu}, NVIDIA H100 80GB HBM3, 81559, 4, 0, 580" for n, gpu in enumerate(uuids)
        ]
        nodes[host] = SimpleNamespace(
            meta=[cid, cluster["image_id"], "running", False, mounts],
            first=list(sample),
            second=list(sample),
            inside=dict(
                devices=uuids,
                links=[["NV18"] * 8] * 8,
                inodes=[11, 12],
                ports={"mlx5_100/1": 400},
                routes=[ip for ip in hosts if ip != host],
            ),
            scripts=[],
            busy=False,
            down=False,
        )

    def fake(host, script, *, timeout=60):
        node = nodes[host]
        node.scripts.append(script)
        if node.down:
            raise RuntimeError("unreachable")
        if script.startswith("docker inspect"):
            return json.dumps(node.meta)
        assert f"docker exec -i {node.meta[0]} {cluster['python']} " in script
        if node.busy:
            return "busy\n"
        return "\n".join(
            [*node.first, json.dumps(node.inside), *node.second, json.dumps(node.meta)]
        )

    monkeypatch.setattr(pool, "ssh", fake)
    return dict(cluster=cluster), list(nodes.values())


def test_dynamic_selection_and_reconnect(rig, tmp_path):
    task, nodes = rig
    hosts = task["cluster"]["hosts"]
    nodes[0].down = True
    nodes[1].busy = True
    nodes[2].second[0] = nodes[2].second[0].replace(", 4, 0,", ", 4, 1,")
    nodes[3].inside["devices"].reverse()
    assert pool.pinned(task, tmp_path) is None
    facts = pool.discover(task, tmp_path)
    assert facts["nodes"] == hosts[4:]
    assert facts["devices"] == [gpu for node in nodes[4:] for gpu in node.inside["devices"]]
    assert facts["container_ids"] == {
        host: nodes[i].meta[0] for i, host in enumerate(hosts) if i >= 4
    }
    assert all(node.scripts for node in nodes)
    assert pool.pinned(task, tmp_path) == facts
    probe = next((tmp_path / "facts/h100-probes").glob("*.json"))
    assert set(json.loads(probe.read_text())["rejected"]) == set(hosts[:4])
    script = nodes[-1].scripts[-1]
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    compile(pool._CONTAINER_PROBE, "container-probe", "exec")
    nodes[0].down = False
    assert pool.discover(task, tmp_path) == facts
    nodes[-1].busy = True
    with pytest.raises(ValueError, match="waiting"):
        pool.discover(task, tmp_path)
    assert pool.pinned(task, tmp_path) == facts
    nodes[-1].busy = False
    nodes[-1].meta[0] = "b" * 64
    with pytest.raises(ValueError, match="waiting"):
        pool.discover(task, tmp_path)


def test_unsafe_mounts_or_container_fail_before_exec(rig, tmp_path):
    task, nodes = rig
    nodes[0].meta[4].append(dict(Type="bind", Source=str(SHARED), Destination="/mnt", RW=False))
    nodes[1].meta[4][0]["RW"] = True
    nodes[2].meta[4][1]["Source"] = "/tmp/incorrect"
    nodes[3].meta[3] = True
    nodes[4].meta[1] = "sha256:" + "0" * 64
    nodes[5].meta[2] = "paused"
    nodes[6].meta[4].pop(0)
    nodes[7].meta[4].append(dict(Type="volume", Source="/tmp/x", Destination="/data", RW=True))
    with pytest.raises(ValueError, match="waiting"):
        pool.discover(task, tmp_path)
    assert all(len(node.scripts) == 1 for node in nodes)
    assert pool.pinned(task, tmp_path) is None


@pytest.mark.parametrize(
    "change",
    [
        dict(work_dir=str(SHARED)),
        dict(inputs_dir=f"{SHARED}/job/data"),
        dict(inputs_dir=f"{SHARED}/../private"),
        dict(container="x;pwd"),
        dict(python="/usr/bin/bash"),
        dict(world_size=30),
        dict(world_size=0),
        dict(gpus_per_node=0),
        dict(gpus_per_node=True),
        dict(framework_root=f"{SHARED}/old/framework"),
        dict(python=f"{SHARED}/old/python3"),
        dict(storage_root="/"),
        dict(inputs_dir="/srv/other-team/inputs"),
        dict(hosts=["-oProxyCommand", "b", "c", "d"]),
        dict(reproduce_nodes=["10.8.1.1"] * 4),
        dict(reproduce_nodes=[f"10.8.2.{n}" for n in range(4)]),
    ],
)
def test_invalid_inventory_never_connects(rig, tmp_path, change):
    task, nodes = rig
    task["cluster"].update(change)
    with pytest.raises(ValueError):
        pool.discover(task, tmp_path)
    assert all(not node.scripts for node in nodes)


def test_network_shared_mounts_and_duplicate_cards(rig, tmp_path):
    task, nodes = rig
    hosts = task["cluster"]["hosts"]
    nodes[0].inside["ports"] = {}
    nodes[1].inside["routes"] = []
    nodes[2].inside["inodes"][0] = 73
    nodes[3].inside["links"] = []
    nodes[4].first = nodes[4].second = nodes[5].first
    nodes[4].inside["devices"] = nodes[5].inside["devices"]
    with pytest.raises(ValueError, match="waiting"):
        pool.discover(task, tmp_path)
    nodes[1].inside["routes"] = hosts
    assert pool.discover(task, tmp_path, exclude=[hosts[4]])["nodes"] == [hosts[1], *hosts[5:]]


def test_reproduction_pins_order_and_filter_leases(rig, tmp_path):
    task, nodes = rig
    hosts = task["cluster"]["hosts"]
    pool.acquire(tmp_path / "sibling", nodes[0].inside["devices"], "other")
    assert hosts[0] not in pool.discover(task, tmp_path / "first")["nodes"]
    order = [hosts[i] for i in (3, 7, 0, 4)]
    task["cluster"]["reproduce_nodes"] = order
    with pytest.raises(ValueError, match="waiting"):
        pool.discover(task, tmp_path / "repro")
    pool.release(tmp_path / "sibling", nodes[0].inside["devices"], "other")
    assert pool.discover(task, tmp_path / "repro")["nodes"] == order


def test_lease_recovery_atomic_and_stale_release(monkeypatch, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    pool.acquire(a, ["g1", "g2"], "run")
    monkeypatch.setenv("FLAGSCALE_HOME", str(b))
    pool.acquire(a, ["g2", "g1"], "run")
    with pytest.raises(ValueError):
        pool.acquire(a, ["g2"], "run")
    with pytest.raises(ValueError):
        pool.acquire(b, ["free", "g1"], "run")
    pool.acquire(b, ["free"], "run")
    pool.release(b, ["free"], "run")
    pool.release(a, ["g1", "g2"], "run")
    pool.acquire(b, ["g1"], "next")
    pool.release(a, ["g1", "g2"], "run")
    with pytest.raises(ValueError):
        pool.acquire(a, ["g1"], "old")


def test_only_one_concurrent_owner(tmp_path):
    def attempt(i):
        try:
            pool.acquire(tmp_path / str(i), ["g0", f"other-{i}"], f"owner-{i}")
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=8) as workers:
        assert sum(workers.map(attempt, range(8))) == 1


def test_ssh_environment_and_failure(monkeypatch):
    host = "10.8.1.105"
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv("FLAGSCALE_HOME", "/private")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "unused")

    def fake(argv, **options):
        assert not any(k.startswith(("OPENAI", "FLAGSCALE", "ANTHROPIC")) for k in options["env"])
        assert host in argv and "StrictHostKeyChecking=yes" in argv
        assert options["input"] == "command" and options["timeout"] == 9
        raise subprocess.TimeoutExpired(argv, 9)

    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(RuntimeError, match="timed out"):
        pool.ssh(host, "command", timeout=9)


def test_pool_uses_requested_node_geometry(rig, tmp_path):
    task, nodes = rig
    cluster = task["cluster"]
    cluster.update(world_size=6, gpus_per_node=2)
    for i, node in enumerate(nodes):
        node.first = node.first[:2]
        node.second = node.second[:2]
        node.inside["devices"] = node.inside["devices"][:2]
        node.inside["links"] = [["X", "NV18"], ["NV18", "X"]]
        node.inside["ports"] = {"mlx5_0/1": 200 if i < 5 else 400}
    info = pool.discover(task, tmp_path)
    assert info["world_size"] == len(info["devices"]) == 6
    assert info["nodes"] == cluster["hosts"][-3:]
    assert pool.pinned(task, tmp_path) == info
    cluster["gpus_per_node"] = 3
    with pytest.raises(ValueError, match="cluster changed"):
        pool.pinned(task, tmp_path)


@pytest.mark.parametrize("authorization", [None, "/", "relative", "/srv/different", "/srv/../srv"])
def test_storage_authorization_required_for_resume(rig, tmp_path, monkeypatch, authorization):
    task, nodes = rig
    pool.discover(task, tmp_path)
    for n in nodes:
        n.scripts.clear()
    if authorization is None:
        monkeypatch.delenv("TRAINING_RSI_STORAGE_ROOT")
    else:
        monkeypatch.setenv("TRAINING_RSI_STORAGE_ROOT", authorization)
    for fn in (pool.pinned, pool.discover):
        with pytest.raises(ValueError, match="TRAINING_RSI_STORAGE_ROOT"):
            fn(task, tmp_path)
    assert all(not n.scripts for n in nodes)


def test_resume_checks_identity_without_requiring_idle(rig):
    task, nodes = rig
    nodes[0].busy = True
    cluster = task["cluster"]
    ip = cluster["hosts"][0]
    pool.confirm_container(cluster, ip, nodes[0].meta[0])
    with pytest.raises(ValueError, match="replaced"):
        pool.confirm_container(cluster, ip, "f" * 64)
    assert all(s.startswith("docker inspect") for s in nodes[0].scripts)
