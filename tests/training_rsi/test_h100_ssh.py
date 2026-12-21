"""Simulate transport failures at the real H100 controller/lease boundary."""

import json
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest
import yaml
from training_rsi import cli, layouts
from training_rsi.adapters import h100_node as node, h100_pool as pool, h100_ssh as transport
from training_rsi.controller import Controller
from training_rsi.runner import Pending
from training_rsi.state import State, read
from training_rsi.task import load_task

SOURCE = Path(cli.__file__).parents[2] / "examples/h100_ssh.yaml"


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    task = load_task(SOURCE)
    hosts = task["cluster"]["hosts"][:4]
    group = dict(
        nodes=hosts,
        devices=[f"GPU-{i}" for i in range(32)],
        container_ids={h: "a" * 64 for h in hosts},
        cluster_id="cluster",
    )
    monkeypatch.setattr(pool, "LOCK_DIR", tmp_path / "leases")
    monkeypatch.setattr(pool, "discover", lambda *a: group)
    return task, group


def test_resume_after_remote_acceptance_never_relaunches(tmp_path, monkeypatch, fleet):
    task, group = fleet
    root = tmp_path / "experiment"
    submitted = []
    bad_ticket = True

    def remote(group, i, req):
        action = req["action"]
        if action == "inputs":
            return dict(
                tokenizer="model", sources=[dict(prefix=f"data/{p}", weight=1) for p in ("a", "b")]
            )
        ticket = req["ticket"]
        if action == "prepare":
            assert req["files"]["hostfile"].splitlines() == [f"{h} slots=8" for h in group["nodes"]]
            assert "h100_observe.py" in req["files"]
        if action == "submit":
            rid = Path(req["base"]).name
            assert read(root / "runs" / rid / "submitted.json")["ticket"] == ticket
            submitted.append((i, ticket))
            if i == 2:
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
                errors=["CUDA out of memory"] if i == 2 else [],
            )
        return dict(ticket=ticket)

    monkeypatch.setattr(transport, "remote", remote)
    with closing(State(root, task)) as state:
        ctl = Controller(state)
        state.put("refs", "start", time.time())
        ctl.h100_facts()
        plan = layouts.make_plan(task, layouts.check_layout(task, {}))
        ctl.freeze(plan)
        with pytest.raises(Pending, match="ack lost"):
            ctl.run(plan, "smoke", "probe")
        (rid,) = state.status()["pending"]
        with pytest.raises(Pending, match="unresolved"):
            ctl.run(plan, "smoke", "different")
    assert sorted(i for i, _ in submitted) == list(range(4))
    with closing(State(root)) as state:
        ctl = Controller(state)
        ctl.h100_facts()
        with pytest.raises(Pending, match="identities"):
            ctl.run(plan, "smoke", "probe")
        with pytest.raises(ValueError, match="locked"):
            pool.acquire(tmp_path / "another", ["GPU-31", "different"], "second")
        bad_ticket = False
        result = ctl.run(plan, "smoke", "probe")
        assert not result["valid"] and result["reason"].startswith("oom:")
        assert result["device_seconds"] == 320 and result["run_id"] == rid
        assert ctl.run(plan, "smoke", "probe") == result
        assert not state.status()["pending"]
    assert len(submitted) == 4 and len({t for _, t in submitted}) == 1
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
        ctl = Controller(state)
        ctl.h100_facts()
        p = layouts.make_plan(task, layouts.check_layout(task, {}))
        with pytest.raises(Pending, match="frozen input"):
            ctl.run(p, "smoke", "probe")
        assert not list(state.root.rglob("submitted.json"))
    pool.acquire(tmp_path / "another", group["devices"], "second")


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
    base = (tmp_path / "experiment" / "new job").resolve()
    request = dict(
        work_dir=str(tmp_path.resolve()),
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
    node.workspace(tmp_path.resolve(), "experiment")
    for origin in (None, "another"):
        with pytest.raises(ValueError, match="remote output"):
            node.workspace(tmp_path.resolve(), origin)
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
        action="inputs",
        work_dir=str(root / "output"),
    )
    model = root / "model"
    model.mkdir()
    for name in ("tokenizer_config.json", "tokenizer.json"):
        (model / name).write_text("{}")
    (model / "config.json").write_text(json.dumps(dict(task["model"], num_hidden_layers=40)))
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
        ctl = Controller(state)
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
    task.setdefault(section, {}).update(extra)
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(task))
    with pytest.raises(ValueError):
        load_task(path)


def test_duplicate_submit_and_wrong_exit_ticket(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    (root / "ready").write_text("ticket")
    calls = []
    monkeypatch.setattr(node.subprocess, "Popen", lambda *a, **kw: calls.append(a))
    request = dict(base=str(root), node=0, ticket="ticket", action="submit")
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
    assert not result["submitted"] and result["device_count"] == 32
    assert cli.main(["run", str(SOURCE), "--root", str(tmp_path / "new"), "--offline"]) == 2
    assert "--offline requires replay" in capsys.readouterr().err
    root = tmp_path / "used"
    root.mkdir()
    (root / "marker").write_text("history")
    assert cli.main(["run", str(SOURCE), "--root", str(root)]) == 2
    assert "cold start" in capsys.readouterr().err
