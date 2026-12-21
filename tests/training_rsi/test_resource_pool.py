"""CPU-only CUDA probe transcripts and real local lease contention."""

from __future__ import annotations

import json
import sqlite3
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
import yaml
from training_rsi import cli
from training_rsi.adapters import cuda, resource_pool as pool, ssh_docker
from training_rsi.environment import environment_id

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
        devices_per_node=8,
        capacity_gib=80,
        hosts=hosts,
    )
    hardware = dict(
        type="cuda",
        model="NVIDIA H100",
        bf16_peak_tflops_per_device=989.4,
        require_nvlink=True,
        require_rdma=True,
    )
    framework = dict(type="megatron", root="/opt/framework", entry_module="example.train")
    execution = dict(
        type="ssh_docker",
        python="/opt/training/bin/python3",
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
            for path, rw in [(execution["inputs_dir"], False), (execution["work_dir"], True)]
        ]
        mounts.append(dict(Type="bind", Source="/dev/null", Destination="/run/nvidia", RW=False))
        uuids = [f"GPU-{UUID(int=i * 8 + n)}" for n in range(8)]
        sample = [
            f"{n}, {gpu}, NVIDIA H100 80GB HBM3, 81559, 4, 0, 580" for n, gpu in enumerate(uuids)
        ]
        nodes[host] = SimpleNamespace(
            meta=[cid, execution["image_id"], "running", False, mounts],
            first=list(sample),
            second=list(sample),
            inside=dict(
                devices=uuids,
                links=[["X" if i == j else "NV18" for j in range(8)] for i in range(8)],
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
        assert f"docker exec -i {node.meta[0]} {execution['python']} " in script
        if node.busy:
            return "busy\n"
        return "\n".join(
            [*node.first, json.dumps(node.inside), *node.second, json.dumps(node.meta)]
        )

    monkeypatch.setattr(pool, "ssh", fake)
    return dict(cluster=cluster, framework=framework, execution=execution, hardware=hardware), list(
        nodes.values()
    )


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
    probe = next((tmp_path / "facts/device-probes").glob("*.json"))
    assert set(json.loads(probe.read_text())["rejected"]) == set(hosts[:4])
    script = nodes[-1].scripts[-1]
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    probe = script.split("<<'RSI_PROBE'\n")[1].split("RSI_PROBE\n")[0]
    compile(probe, "container-probe", "exec")
    assert facts["cluster_id"] == environment_id(task)
    assert "execution" not in facts and "cluster" not in facts and "task" not in facts
    assert (tmp_path / "device-group.json").is_file()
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
        dict(capacity_gib=-1),
        dict(capacity_gib=[80]),
        dict(capacity_gib=float("nan")),
        dict(model="NVIDIA"),
        dict(model=""),
        dict(model="NVIDIA H100\n"),
        dict(bf16_peak_tflops_per_device=0),
        dict(bf16_peak_tflops_per_device=True),
        dict(require_nvlink="true"),
        dict(require_rdma=0),
        dict(devices_per_node=0),
        dict(devices_per_node=True),
        dict(root=f"{SHARED}/old/framework"),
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
    key = next(iter(change))
    section = next(
        (name for name in ("execution", "framework", "hardware") if key in task[name]), "cluster"
    )
    task["execution" if key == "reproduce_nodes" else section].update(change)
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
    task["execution"]["reproduce_nodes"] = order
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


@pytest.mark.parametrize(
    ("command", "busy"),
    [
        ("sleep", False),
        ("python3.11", True),
        ("torchrun", True),
        ("pt_elastic", True),
        ("pt_main_thread", True),
        ("mpirun", True),
    ],
)
def test_docker_top_requires_pid_and_matches_only_the_command(command, busy):
    # Execute the actual shell probe with a local Docker stand-in. A successful
    # container has at least one process, with the PID column required by Docker.
    stub = """
readlink() { echo "$3"; }
docker() {
  test "$*" = "top test-container -eo pid,comm" || return 1
  printf "PID     COMMAND\\n   71    sleep\\n  120\\t%s   \\n" "$process"
}
process="$1"
set -- test-container /inputs /work
"""
    result = subprocess.run(
        ["bash", "-se", "--", command],
        input=stub + pool._SAMPLE + '}\nsample "$1"\n',
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.strip() == ("busy" if busy else "")


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        ("No such container", "Docker container not found"),
        ("No such object", "Docker container not found"),
        ("access denied", "docker inspect failed"),
        ("top", "docker top failed"),
        ("empty top", "docker top failed"),
        ("connection", "SSH connection failed"),
    ],
)
def test_probe_reports_only_the_failed_stage(monkeypatch, failure, expected):
    host = "10.0.0.1"
    inspect = pool._inspect({"execution": {"container": "test-container"}})
    sample = "set -- test-container /inputs /work\n" + pool._SAMPLE + '}\nsample "$1"\n'
    script = sample if failure in ("top", "empty top") else inspect
    local_run = subprocess.run

    def fake_ssh(argv, **options):
        assert argv[0] == "ssh" and options["input"] == script
        if failure == "connection":
            return SimpleNamespace(returncode=255, stderr="sensitive network detail")
        stub = """
readlink() { echo "$3"; }
docker() {
  echo "$problem: sensitive detail" >&2
  if [ "$problem" = "empty top" ]; then echo 'PID COMMAND'; return 0; fi
  return 1
}
problem="$1"
"""
        return local_run(
            ["bash", "-se", "--", failure],
            input=stub + script + "\n",
            text=True,
            capture_output=True,
        )

    monkeypatch.setattr(subprocess, "run", fake_ssh)
    with pytest.raises(RuntimeError) as caught:
        pool.ssh(host, script)
    assert str(caught.value) == f"{host} {expected}"


def test_pool_uses_requested_node_geometry(rig, tmp_path):
    task, nodes = rig
    cluster = task["cluster"]
    cluster.update(world_size=6, devices_per_node=2)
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
    cluster["devices_per_node"] = 3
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
    pool.confirm_container(task, ip, nodes[0].meta[0])
    with pytest.raises(ValueError, match="replaced"):
        pool.confirm_container(task, ip, "f" * 64)
    assert all(s.startswith("docker inspect") for s in nodes[0].scripts)


def replace_inventory(node, old, new):
    for rows in (node.first, node.second):
        rows[:] = [line.replace(old, new) for line in rows]


def test_hardware_selected_by_task_and_capacity(rig, tmp_path):
    task, nodes = rig
    task["hardware"]["model"] = "NVIDIA H200"
    task["cluster"]["capacity_gib"] = [141] * task["cluster"]["world_size"]
    for node in nodes[1:]:
        replace_inventory(node, "H100 80GB HBM3, 81559", "H200, 143771")
    replace_inventory(nodes[1], "143771", "135168")
    replace_inventory(nodes[2], "H200", "H2000")
    replace_inventory(nodes[3], "H200", "H200X")
    facts = pool.discover(task, tmp_path)
    assert facts["nodes"] == task["cluster"]["hosts"][4:]
    assert all(detail["model"] == "NVIDIA H200" for detail in facts["details"].values())
    assert facts == pool.pinned(task, tmp_path)
    task["hardware"]["model"] = "NVIDIA H100"
    with pytest.raises(ValueError, match="cluster changed"):
        pool.pinned(task, tmp_path)


def test_reject_mixed_models_or_driver_versions_even_when_prefix_matches(rig, tmp_path):
    task, nodes = rig
    task["execution"]["reproduce_nodes"] = task["cluster"]["hosts"][:4]
    replace_inventory(nodes[0], "H100 80GB HBM3", "H100 PCIe")
    with pytest.raises(pool.GroupUnavailable):
        pool.discover(task, tmp_path)
    replace_inventory(nodes[0], "H100 PCIe", "H100 80GB HBM3")
    for sample in [nodes[1].first, nodes[1].second]:
        sample[1] = sample[1].replace("H100 80GB HBM3", "H100 NVL")
    with pytest.raises(pool.GroupUnavailable):
        pool.discover(task, tmp_path)
    replace_inventory(nodes[1], "H100 NVL", "H100 80GB HBM3")
    replace_inventory(nodes[3], ", 580", ", 590")
    with pytest.raises(pool.GroupUnavailable):
        pool.discover(task, tmp_path)


def test_topology_requirements_are_explicit_and_independent(rig, tmp_path):
    task, nodes = rig
    for node in nodes:
        node.inside["ports"] = {}
        node.inside["links"] = [["X" if i == j else "SYS" for j in range(8)] for i in range(8)]
    for require_nvlink in (True, False):
        task["hardware"].update(require_nvlink=require_nvlink, require_rdma=not require_nvlink)
        with pytest.raises(pool.GroupUnavailable):
            pool.discover(task, tmp_path)
    task["hardware"].update(require_nvlink=False, require_rdma=False)
    first = pool.discover(task, tmp_path)
    nodes[0].inside["links"][0][1] = "PIX"
    with pytest.raises(pool.GroupUnavailable):
        pool.discover(task, tmp_path)
    assert first == pool.pinned(task, tmp_path)


def test_wrong_model_or_missing_links_in_second_host_sample(rig, tmp_path):
    task, nodes = rig
    for node in nodes[:4]:
        node.second[0] = node.second[0].replace("H100", "H100A")
    for node in nodes[4:]:
        node.inside["links"][0] = ["NV0"] * 8
    with pytest.raises(pool.GroupUnavailable):
        pool.discover(task, tmp_path)


@pytest.mark.parametrize(
    ("section", "key", "new"),
    [
        ("execution", "image_id", "sha256:" + "f" * 64),
        ("execution", "work_dir", f"{SHARED}/another"),
        ("framework", "root", "/opt/new-framework"),
        ("hardware", "require_nvlink", False),
    ],
)
def test_changed_environment_on_resume_makes_no_ssh_calls(rig, tmp_path, section, key, new):
    task, nodes = rig
    pool.discover(task, tmp_path)
    for n in nodes:
        n.scripts.clear()
    task[section][key] = new
    with pytest.raises(ValueError, match="cluster changed"):
        pool.discover(task, tmp_path)
    assert all(not n.scripts for n in nodes)


def test_old_device_leases_are_read_only_and_prevent_new_claims(tmp_path):
    pool.acquire(tmp_path, ["one"], "existing")
    legacy = pool.LOCK_DIR / "previous.sqlite"
    with closing(sqlite3.connect(legacy)) as db, db:
        db.execute("CREATE TABLE leases(gpu TEXT PRIMARY KEY, root TEXT, owner TEXT)")
        db.execute("INSERT INTO leases VALUES('old', 'old-root', 'busy')")
    before = (legacy.stat().st_mtime_ns, legacy.read_bytes())
    with pytest.raises(ValueError, match="older device leases"):
        pool.acquire(tmp_path, ["two"], "another")
    pool.acquire(tmp_path, ["one"], "existing")
    pool.release(tmp_path, ["one"], "existing")
    with closing(sqlite3.connect(pool.LOCK_DIR / "devices.sqlite")) as db:
        assert not db.execute("SELECT * FROM leases").fetchall()
    assert before == (legacy.stat().st_mtime_ns, legacy.read_bytes())
    with closing(sqlite3.connect(legacy)) as db, db:
        db.execute("DELETE FROM leases")
    pool.acquire(tmp_path, ["two"], "another")
    pool.release(tmp_path, ["two"], "another")


def test_unreadable_old_lease_database_fails_closed(tmp_path):
    pool.LOCK_DIR.mkdir()
    (pool.LOCK_DIR / "other.sqlite").write_text("damaged")
    with pytest.raises(ValueError, match="cannot verify older"):
        pool.acquire(tmp_path, ["unused"], "owner")


def test_mount_access_is_hardware_specific():
    assert cuda.allowed_mount("/dev/nvidia0", "/dev/nvidia0", True)
    assert cuda.allowed_mount("/usr/bin/nvidia-smi", "/usr/bin/nvidia-smi", False)
    assert not cuda.allowed_mount("/usr/bin/nvidia-smi", "/usr/bin/nvidia-smi", True)
    assert not cuda.allowed_mount("/dev/nvidia0", "/dev/nvidia1", True)


def test_container_topology_distinguishes_column_header_and_peer_rows():
    def smi(argv, *, text):
        assert argv[0] == "nvidia-smi" and text
        if argv[1] == "--query-gpu=uuid":
            return "uuid-a\nuuid-b\n"
        assert argv[1:] == ["topo", "-m"]
        return """        GPU0    GPU1    NIC0    CPU Affinity
GPU0    X       NV18    PIX     0-31
GPU1    NV18    X       SYS     32-63
NIC0    PIX     SYS     X
Legend:
    X = Self
"""

    info = {}
    exec(cuda.CONTAINER_PROBE, {"subprocess": SimpleNamespace(check_output=smi), "info": info})
    assert info == {"devices": ["uuid-a", "uuid-b"], "links": [["X", "NV18"], ["NV18", "X"]]}


def test_pinned_devices_must_agree_with_probed_order(rig, tmp_path):
    task, _ = rig
    group = pool.discover(task, tmp_path)
    group["devices"].reverse()
    with pytest.raises(ValueError, match="probe records"):
        pool.validate_group(task, group)


def test_incompatible_hardware_stops_before_ssh(rig, tmp_path):
    task, nodes = rig
    task["hardware"]["type"] = "simulated"
    with pytest.raises(ValueError, match="incompatible hardware"):
        pool.discover(task, tmp_path)
    assert all(not n.scripts for n in nodes)


@pytest.mark.parametrize(
    "requested,detected,group",
    [
        ("NVIDIA H100", "NVIDIA H100 80GB HBM3", 0),
        ("NVIDIA H200", "NVIDIA H200", 1),
    ],
)
def test_cli_preflight_selects_only_requested_model(
    rig, tmp_path, monkeypatch, capsys, requested, detected, group
):
    rig_task, nodes = rig
    for node in nodes[4:]:
        replace_inventory(node, "H100 80GB HBM3, 81559", "H200, 143771")
    source = Path(__file__).parents[2] / "tasks/training-rsi/qwen36-h100/task.yaml"
    task = yaml.safe_load(source.read_text())
    task.pop("guide")
    task["execution"] = rig_task["execution"]
    task["cluster"] = rig_task["cluster"]
    task["hardware"]["model"] = requested
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(task))
    probe = tmp_path / "probe"

    def read_inputs(group, i, req):
        assert req["action"] == "inputs"
        return dict(
            entry="f" * 64,
            tokenizer="model",
            sources=[dict(prefix=f"data/{p}", weight=1) for p in ("a", "b")],
        )

    monkeypatch.setattr(ssh_docker, "remote", read_inputs)
    assert cli.main(["preflight", str(path), "--root", str(probe)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["platform"] == requested
    assert result["observed_model"] == detected
    assert result["nodes"] == task["cluster"]["hosts"][4 * group : 4 * (group + 1)]
    assert result["device_count"] == 32
    assert not result["submitted"] and not (probe / "runs").exists()
