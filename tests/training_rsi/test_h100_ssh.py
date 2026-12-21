"""Simulate transport failures at the real H100 controller/lease boundary."""

import json
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from training_rsi import cli, layouts
from training_rsi.adapters import h100_node as node, h100_pool as pool, h100_ssh as transport
from training_rsi.operations import Tools
from training_rsi.runner import Pending
from training_rsi.state import Conflict, State, digest, publish, read
from training_rsi.task import load_task

SOURCE = Path(__file__).resolve().parents[2] / "tasks/training-rsi/qwen36-h100/task.yaml"


@pytest.fixture(autouse=True)
def authorized(monkeypatch, tmp_path):
    example = yaml.safe_load(SOURCE.read_text())
    storage = str(Path(example["cluster"]["inputs_dir"]).parent)
    monkeypatch.setenv("TRAINING_RSI_STORAGE_ROOT", storage)
    monkeypatch.setattr(pool, "ssh", lambda *args, **kw: pytest.fail("no live SSH in this suite"))
    monkeypatch.setattr(pool, "LOCK_DIR", tmp_path / "leases")


@pytest.fixture
def fleet(request, monkeypatch):
    task = load_task(SOURCE)
    cluster = task["cluster"]
    if getattr(request, "param", None):
        size, width = request.param
        cluster.update(
            world_size=size * width, gpus_per_node=width, capacity_gib=[80] * (size * width)
        )
    hosts = cluster["hosts"][: pool.node_count(cluster)]
    group = dict(
        nodes=hosts,
        devices=[f"GPU-{i}" for i in range(cluster["world_size"])],
        container_ids={h: "a" * 64 for h in hosts},
        cluster_id=digest(cluster),
    )

    def discover(task, root):
        publish(root / "h100-group.json", group)
        return group

    monkeypatch.setattr(pool, "discover", discover)
    return task, group


@pytest.mark.parametrize("fleet", [None, (2, 4)], indirect=True)
def test_resume_after_remote_acceptance_never_relaunches(tmp_path, monkeypatch, fleet):
    task, group = fleet
    root = tmp_path / "experiment"
    size = len(group["nodes"])
    width = task["cluster"]["gpus_per_node"]
    submitted = []
    recoveries = []

    def confirm(cluster, host, cid):
        assert group["container_ids"][host] == cid
        recoveries.append(host)

    monkeypatch.setattr(pool, "confirm_container", confirm)
    bad_ticket = True

    def remote(group, i, req):
        action = req["action"]
        if action == "inputs":
            return dict(
                tokenizer="model", sources=[dict(prefix=f"data/{p}", weight=1) for p in ("a", "b")]
            )
        ticket = req["ticket"]
        if action == "prepare":
            assert req["files"]["hostfile"].splitlines() == [
                f"{h} slots={width}" for h in group["nodes"]
            ]
            assert "h100_observe.py" in req["files"]
            job = json.loads(req["files"]["launch.json"])
            assert job["gpus_per_node"] == width and job["world_size"] == size * width
            assert job["pythonpath"].split(":")[0] == task["cluster"]["framework_root"]
        if action == "submit":
            rid = Path(req["base"]).name
            assert read(root / "runs" / rid / "submitted.json")["ticket"] == ticket
            submitted.append((i, ticket))
            if i == size - 1:
                raise TimeoutError("ack lost")
        if action == "status":
            return dict(status="finished")
        if action == "collect":
            return dict(
                status="finished",
                node=i,
                host=group["nodes"][i],
                ticket="other" if i == 1 and bad_ticket else ticket,
                started=2,
                ended=12,
                code=1,
                records=[],
                lines=[],
                errors=["CUDA out of memory"] if i == size - 1 else [],
            )
        return dict(ticket=ticket)

    monkeypatch.setattr(transport, "remote", remote)
    with closing(State(root, task)) as state:
        ctl = Tools(state)
        state.put("refs", "start", time.time())
        ctl.h100_facts()
        plan = layouts.make_plan(task, layouts.check_layout(task, {}))
        ctl.freeze(plan)
        with pytest.raises(Pending, match="ack lost"):
            ctl.run(plan, "smoke", "probe")
        (rid,) = state.status()["pending"]
        with pytest.raises(Pending, match="unresolved"):
            ctl.run(plan, "smoke", "different")
    assert sorted(i for i, _ in submitted) == list(range(size))
    with closing(State(root)) as state:
        ctl = Tools(state)
        ctl.h100_facts()
        with monkeypatch.context() as broken:
            broken.delenv("TRAINING_RSI_STORAGE_ROOT")
            with pytest.raises((ValueError, Pending), match="TRAINING_RSI_STORAGE_ROOT"):
                ctl.run(plan, "smoke", "probe")
        assert not recoveries
        with pytest.raises(Pending, match="identities"):
            ctl.run(plan, "smoke", "probe")
        with pytest.raises(ValueError, match="locked"):
            pool.acquire(tmp_path / "another", [group["devices"][-1], "different"], "second")
        bad_ticket = False
        result = ctl.run(plan, "smoke", "probe")
        assert not result["valid"] and result["reason"].startswith("oom:")
        assert result["device_seconds"] == size * width * 10 and result["run_id"] == rid
        assert ctl.run(plan, "smoke", "probe") == result
        assert not state.status()["pending"]
    assert len(submitted) == size and len({t for _, t in submitted}) == 1
    pool.acquire(tmp_path / "another", group["devices"], "second")


def test_failed_preparation_never_submits_or_strands_lease(tmp_path, monkeypatch, fleet):
    task, group = fleet

    def remote(group, i, req):
        if req["action"] == "inputs":
            return dict(tokenizer="model", sources=[dict(prefix=x, weight=1) for x in ("a", "b")])
        assert req["action"] in ("prepare", "check")
        if req["action"] == "check":
            raise RuntimeError("frozen input changed")
        return dict(ticket=req["ticket"])

    monkeypatch.setattr(transport, "remote", remote)
    with closing(State(tmp_path / "run", task)) as state:
        state.put("refs", "start", time.time())
        ctl = Tools(state)
        ctl.h100_facts()
        p = layouts.make_plan(task, layouts.check_layout(task, {}))
        with pytest.raises(Pending, match="frozen input"):
            ctl.run(p, "smoke", "probe")
        assert not list(state.root.rglob("submitted.json"))
    pool.acquire(tmp_path / "another", group["devices"], "second")


@pytest.mark.parametrize("fleet", [(2, 4)], indirect=True)
def test_release_requires_current_authorization_and_complete_terminal_group(
    tmp_path, monkeypatch, fleet
):
    task, group = fleet
    root = tmp_path / "run"
    work = root / "runs/r-1"
    order = dict(experiment_id="current", run_id=work.name, devices=group["devices"])
    ticket = transport.ticket_for(root, order)
    pool.acquire(root, group["devices"], ticket)
    publish(root / "task.json", task)
    receipt = dict(status="failed", ticket=ticket, run_id=work.name, terminal_nodes=[0, 1])
    for change in (dict(ticket="wrong"), dict(terminal_nodes=[0]), dict(run_id="r-2")):
        publish(work / "receipt.json", dict(receipt, **change))
        with pytest.raises(Conflict, match="cannot release"):
            transport.release_completed(work, order)
    publish(work / "receipt.json", receipt)
    with monkeypatch.context() as revoked:
        revoked.delenv("TRAINING_RSI_STORAGE_ROOT")
        with pytest.raises(ValueError, match="TRAINING_RSI_STORAGE_ROOT"):
            transport.release_completed(work, order)
    with pytest.raises(ValueError, match="locked"):
        pool.acquire(tmp_path / "other", group["devices"], "another")
    transport.release_completed(work, order)
    pool.acquire(tmp_path / "other", group["devices"], "another")


def test_supervisor_uses_hostfile_geometry_for_launch_and_collection(tmp_path, monkeypatch):
    workspace = tmp_path.resolve()
    node.workspace(workspace, "experiment", claim=True)
    base = workspace / "experiment/run"
    folder = base / "node1"
    folder.mkdir(parents=True)
    (base / "ready").write_text("ticket")
    (base / "hostfile").write_text("10.0.0.1 slots=2\n10.0.0.2 slots=2\n10.0.0.3 slots=2\n")
    publish(
        base / "launch.json",
        dict(
            gpus_per_node=2, world_size=6, env={}, port=23456, args=[], pythonpath="/test/framework"
        ),
    )
    launched = []

    def popen(cmd, **kwargs):
        launched.append(cmd)
        return SimpleNamespace(pid=42, wait=lambda: 0)

    def no_children():
        raise ChildProcessError

    monkeypatch.setattr(node, "__file__", str(base / "node.py"))
    monkeypatch.setattr(node, "proc_start", lambda pid: "live")
    monkeypatch.setattr(node.subprocess, "Popen", popen)
    monkeypatch.setattr(node.ctypes, "CDLL", lambda *args: SimpleNamespace(prctl=lambda *a: 0))
    monkeypatch.setattr(node.os, "wait", no_children)
    node.supervise(1)
    (command,) = launched
    assert command[command.index("--nproc-per-node") + 1] == "2"
    assert command[command.index("--nnodes") + 1] == "3"
    request = dict(
        base=str(base),
        node=1,
        ticket="ticket",
        action="collect",
        work_dir=str(workspace),
        origin_id="experiment",
        world_size=6,
        gpus_per_node=2,
    )
    with pytest.raises(ValueError, match="terminal"):
        node.serve(request)
    monkeypatch.setattr(node, "proc_start", lambda pid: None)
    for rank in range(6):
        publish(base / f"rank_{rank}.json", dict(rank=rank))
    assert node.serve(request)["records"] == [{"rank": 2}, {"rank": 3}]
    with pytest.raises(ValueError, match="node index"):
        node.serve(dict(request, node=3))


def test_remote_helper_runs_as_sent_without_shell_expansion(tmp_path, monkeypatch, fleet):
    task, group = fleet

    def local(host, script, timeout):
        assert host == group["nodes"][0]
        body = script.split("<<'TRAINING_RSI'\n")[1].rsplit("\nTRAINING_RSI", 1)[0]
        # Offline CI may disallow even a loopback bind. Only stub this kernel call.
        stub = "import socket\nsocket.socket.bind = lambda self, address: None\n"
        return subprocess.run(
            [sys.executable, "-I", "-B", "-"],
            input=stub + body,
            text=True,
            capture_output=True,
            check=True,
        ).stdout

    monkeypatch.setattr(pool, "ssh", local)
    monkeypatch.setenv("TRAINING_RSI_STORAGE_ROOT", str(tmp_path.resolve()))
    work = tmp_path.resolve() / "work"
    work.mkdir()
    cluster = dict(
        task["cluster"], work_dir=str(work), inputs_dir=str(tmp_path.resolve() / "inputs")
    )
    group = dict(group, cluster=cluster, cluster_id=digest(cluster))
    base = work / "experiment" / "new job"
    request = dict(
        work_dir=str(work),
        origin_id="experiment",
        base=str(base),
        ticket="abc",
        files={"hostfile": "$(hostname)"},
        master="127.0.0.1",
        port=0,
        action="prepare",
    )
    assert transport.remote(group, 0, request) == dict(ticket="abc")
    assert (base / "hostfile").read_text() == "$(hostname)"
    node.workspace(work, "experiment")
    for origin in (None, "another"):
        with pytest.raises(ValueError, match="remote output"):
            node.workspace(work, origin)
    with pytest.raises(RuntimeError, match="foreign experiment"):
        transport.remote(group, 0, dict(request, ticket="different"))
    with pytest.raises(RuntimeError, match="outside"):
        transport.remote(
            group, 0, dict(request, base=str(base.parent / "bad"), files={"../a": "bad"})
        )


def test_remote_input_inventory_is_complete_and_confined(tmp_path, fleet):
    task, group = fleet
    root = tmp_path.resolve()
    (root / "output").mkdir()
    req = dict(
        transport.input_fields(task),
        inputs=str(root),
        entrypoint=str(SOURCE),
        framework_root=str(SOURCE.parent),
        action="inputs",
        work_dir=str(root / "output"),
    )
    model = root / "model"
    model.mkdir()
    for name in ("tokenizer_config.json", "tokenizer.json"):
        (model / name).write_text("{}")
    (model / "config.json").write_text(
        json.dumps(dict(task["model"], num_hidden_layers=task["model"]["num_layers"]))
    )
    blend = dict(
        complete=True, tokenizer="model", sources=[dict(prefix=s, weight=1) for s in ("a", "b")]
    )
    for name in ("a.idx", "a.bin", "b.idx", "b.bin"):
        (root / name).write_bytes(b"1")

    def inventory():
        (root / "blend.json").write_text(json.dumps(blend))
        return node.serve(req)

    assert len(inventory()["sources"]) == 2
    blend["complete"] = False
    with pytest.raises(ValueError, match="complete mixed"):
        inventory()
    blend["complete"] = True
    original = blend["sources"].pop()
    with pytest.raises(ValueError, match="complete mixed"):
        inventory()
    req["min_sources"] = 1
    req["model"] = dict(req["model"])
    req["model"].pop("num_experts")
    assert len(inventory()["sources"]) == 1
    blend["sources"].append(original)
    with pytest.raises(ValueError, match="outside"):
        node.serve(dict(req, framework_root=str(root)))
    (root / "link").symlink_to(model)
    for path in ("link", "../model", str(model)):
        blend["tokenizer"] = path
        with pytest.raises(ValueError, match="outside"):
            inventory()


def test_busy_fleet_reprobes_then_pins_without_changing_mode(tmp_path, monkeypatch, fleet):
    task, group = fleet
    delays = []

    def probe(*args):
        if not delays:
            raise pool.GroupUnavailable("busy")
        return group

    monkeypatch.setattr(transport, "discover", probe)
    monkeypatch.setattr(time, "sleep", delays.append)
    with closing(State(tmp_path / "search", task)) as state:
        ctl = Tools(state)
        assert ctl.h100_facts() == group
        assert delays == [5]
        assert ctl.h100_facts() == group
        assert delays == [5]


@pytest.mark.parametrize(
    ("section", "extra"),
    [
        ("model", {"tensor_model_parallel_size": 2}),
        ("update", {"load": "/history"}),
        ("search", {"layouts": [{"tp": 2}]}),
        ("cluster", {"template": "old.yaml"}),
        ("cluster", {"origin_id": "old"}),
        ("search", {"sources": {"past": {"source": "../past.py"}}}),
    ],
)
def test_no_imported_layout_or_past_job(tmp_path, section, extra):
    task = yaml.safe_load(SOURCE.read_text())
    task.pop("guide", None)
    task.setdefault(section, {}).update(extra)
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(task))
    with pytest.raises(ValueError):
        load_task(path)


def test_duplicate_submit_and_wrong_exit_ticket(tmp_path, monkeypatch):
    workspace = tmp_path.resolve()
    node.workspace(workspace, "experiment", claim=True)
    root = workspace / "experiment" / "run"
    root.mkdir(parents=True)
    (root / "ready").write_text("ticket")
    calls = []
    monkeypatch.setattr(node.subprocess, "Popen", lambda *a, **kw: calls.append(a))
    request = dict(
        base=str(root),
        node=0,
        ticket="ticket",
        action="submit",
        work_dir=str(workspace),
        origin_id="experiment",
        world_size=6,
        gpus_per_node=2,
    )
    assert node.serve(request)["status"] == "submitted"
    assert node.serve(request)["status"] == "unknown"
    assert len(calls) == 1
    (root / "node0/exit.json").write_text(json.dumps(dict(ticket="wrong")))
    with pytest.raises(ValueError, match="mismatched"):
        node.serve(dict(request, action="status"))


def test_preflight_only_and_cold_start(tmp_path, monkeypatch, fleet, capsys):
    task, group = fleet

    def remote(group, i, req):
        assert req["action"] == "inputs"
        return dict(tokenizer="model", sources=[dict(prefix=x, weight=1) for x in ("a", "b")])

    monkeypatch.setattr(transport, "remote", remote)
    assert cli.main(["preflight", str(SOURCE), "--root", str(tmp_path / "probe")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert not result["submitted"] and result["device_count"] == task["cluster"]["world_size"]
    with pytest.raises(SystemExit):
        cli.main(["init", str(SOURCE), "--root", str(tmp_path / "new"), "--offline"])
    assert "--offline" in capsys.readouterr().err
    assert not (tmp_path / "new").exists()
    root = tmp_path / "used"
    root.mkdir()
    (root / "marker").write_text("history")
    assert cli.main(["init", str(SOURCE), "--root", str(root)]) == 2
    assert "cold start" in capsys.readouterr().err
