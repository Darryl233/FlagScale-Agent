"""Replay the JN HLE trace, module inventory and feedback into an isolated ledger.

Run: python -m tests.training_rsi.replay_researchers /path/to/trsi-jn-layered.RUN
The directory contains work/ (dfd29b9d) and inventory-live/work/ (0e92b06b).
Uses real Profile parsing, historical inventory, candidate and outcome data, and
real workflow/tool logic. Researcher replies, process launches, reassignment of
expert permutation and the request to verify the baseline are simulated. This
tests routing across restarts, not process history restoration or performance.
"""

import json
import os
import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from . import test_continuity as c
from .test_layered import MESSAGES
from flagscale_agent.react.training.analysis_tools import Profile
from flagscale_agent.react.training.protocol import VERSION
from flagscale_agent.react.training.runtime import TrainingRuntime
from flagscale_agent.react.training.tools import Research
from flagscale_agent.react.training.workflow import Workflow

EXPECTED = {
    "moe.token_dispatcher",
    "moe.experts",
    "gated_delta_net",
    "full_attention",
    "moe.router",
    "output_projection_loss",
    "optimizer_grad_sync",
}


def _offline(work):
    path = work / "search/state.sqlite"
    if path.resolve(strict=True) != path or any(
        Path(str(path) + suffix).exists() for suffix in ("-wal", "-journal")
    ):
        raise ValueError("use a closed, checkpointed ledger without symlinks")
    return closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True))


def _data(db, ref):
    [(raw,)] = db.execute("SELECT data FROM records WHERE ref=?", (ref,))
    return json.loads(raw)


def _replay(root, env, source, inventory):
    calls = []
    home = root / ".flagscale"
    for key in tuple(os.environ):
        if key.startswith("FLAGSCALE_"):
            env.delenv(key)
    env.chdir(root)
    env.setenv("FLAGSCALE_HOME", str(home))
    env.setenv("FLAGSCALE_TRAINING_ROOT", str(root))

    def coordinator():
        ledger = SimpleNamespace(get=lambda _: None, active_ids=lambda: [])
        rt = TrainingRuntime(home / "sessions" / "replay", ledger)
        rt.ensure()

        def spawn(name, **spec):
            assert name == "spawn_worker"
            constraints = spec["constraints"]
            assert constraints["role"] == "researcher" and "submit" not in constraints
            calls.append(spec)
            task = f"{len(calls):012x}"
            rt.store.delegate(task, constraints, spec["goal"], protocol=VERSION)
            return "spawned task " + task

        tools = SimpleNamespace(execute=spawn, disabled=set(), calls=calls)
        rt.workflow = Workflow.bind(rt, tools, MESSAGES)
        assert rt.workflow.layered
        rt.workflow.deliver([], {}, True)
        return rt.workflow

    def ask(action, **kwargs):
        answer = Research(flow.rt).execute(action, **kwargs)
        assert not answer.startswith("ERROR"), answer
        return json.loads(answer)

    flow = coordinator()
    store = flow.rt.store
    captured = Profile(flow.rt).execute("trace", input="rank0.json.gz")
    assert not captured.startswith("ERROR"), captured
    trace = json.loads(captured)
    assert not trace["graph_verified"] and trace["kernel_events"] == 37271
    assert trace["events"] == 782934
    original = _data(source, "profile/a3939e27b18e0aad6d3c20c9@1")
    assert trace["input_sha256"] == original["input_sha256"]
    [profile] = inventory["evidence_refs"]
    assert trace["input_sha256"] == inventory["sha256"]
    capture = trace["ref"]
    c.update(flow, capture)
    initial = len(calls)
    assert initial == 4
    for i in range(initial):
        child = c.launch(flow, env, root, index=i)
        assert capture in c.receive(child)["records"]
        if child.research_layer == "model":
            assert child.research_target is None
            c.send(child, evidence_refs=[capture], modules=inventory["modules"])
        else:
            c.send(child)

    # Crash between inventory acceptance and expansion. Reconstruct all coordinator state.
    flow = coordinator()
    targets = []
    candidate = "candidate/ep-perm-static@1"
    for i in range(initial, len(calls)):
        child = c.launch(flow, env, root, index=i)
        assert child.research_layer == "model" and capture in c.receive(child)["records"]
        targets.append(child.research_target)
        if child.research_target == "moe.token_dispatcher":
            owner, issue = child.actor, child.issue
            created = c.authored(
                child, "candidate", "ep-perm-static", _data(source, candidate), [capture]
            )
            assert created == candidate
            c.send(child, outputs=[candidate])
        else:
            c.send(child)
    assert sorted(targets) == sorted(EXPECTED), targets
    flow = coordinator()

    def team(turns):
        members = ask("team")["researchers"]
        assert len({m["to"] for m in members}) == len(members) == initial + len(targets)
        [entry] = [m for m in members if m["to"] == owner]
        assert entry["investigation"] == issue and entry["target"] == "moe.token_dispatcher"
        assert entry["turns"] == turns and entry["status"] == "waiting", entry
        assert len(calls) == initial + len(targets) + turns - 1

    def continued():
        child = c.launch(flow, env, root)
        issued = store.lookup(f"delegation/{child.actor}@1")["data"]
        assert child.issue == issue and issued["session_id"] == owner and child.grant is None
        return child, c.receive(child)

    def follow_up(question, **destination):
        reply = ask("message", **destination, message=question)
        assert reply["status"] == "dispatched" and reply["to"] == owner, reply
        child, _ = continued()
        assert reply["delegation"] == f"delegation/{child.actor}@1"
        assert question in calls[-1]["goal"]
        return child

    team(1)
    for turn, destination in enumerate((dict(ref=candidate), dict(to=owner)), 2):
        question = f"复核专家置换的适用条件，追问 {turn}"
        child = follow_up(question, **destination)
        c.update(flow, c.send(child))
        flow = coordinator()
        # Repeating the same message after restart must find the existing turn.
        duplicate = ask("message", **destination, message=question)
        assert duplicate["delegation"] == f"delegation/{child.actor}@1"
        team(turn)

    def settle(job, parents):
        # Project only historical routing metadata. Never copy launch commands or grants.
        old = _data(source, f"attempt/{job}@1")
        data = {k: old[k] for k in ("purpose", "endpoints")}
        attempt = store.record("main", "attempt", job, data, sources=parents)
        done = store.record(
            "observer", "settled", job, _data(source, f"settled/{job}@1"), sources=[attempt]
        )
        return attempt, done

    # An unrelated run must not wake the researcher. A failed trial must, even
    # though two questions were answered after the original subscription.
    _, unrelated = settle("c4-block37", [])
    c.update(flow, unrelated)
    team(3)
    _, failed = settle("s1-perm", [candidate])
    flow = coordinator()
    child, view = continued()
    assert list(view["experimental_feedback"]) == [failed]
    corrected = "candidate/ep-perm-static@2"
    created = store.record(
        child.actor,
        "candidate",
        "ep-perm-static",
        _data(source, corrected),
        expected=1,
        issue=issue,
        sources=[candidate, failed, f"delegation/{child.actor}@1"],
    )
    assert created == corrected
    c.update(flow, c.send(child, outputs=[corrected], evidence_refs=[failed]))
    team(4)
    attempt, done = settle("d2-expcount", [corrected])
    c.update(flow, done)
    team(4)
    proof = "evidence/per-expert-static-table-verdict@1"
    store.record(
        "main",
        "evidence",
        "per-expert-static-table-verdict",
        _data(source, proof),
        sources=[attempt, done, corrected],
    )
    flow = coordinator()
    child, view = continued()
    assert list(view["experimental_feedback"]) == [proof]
    receipt = c.send(child, evidence_refs=[proof])
    c.update(flow, receipt, capture, failed, done, proof)
    flow = coordinator()
    team(5)

    # The coordinator asks for an independent audit of a *baseline* run.
    # Never claim this measurement as the expert-permutation candidate's result.
    run = "v2-rebuild-verify"
    attempt, done = settle(run, [])
    child = follow_up("请在交付包基线复跑的测量可用后复核工作量。", to=owner, sources=[attempt])
    c.update(flow, c.send(child, watch=[attempt]), done)
    team(6)
    measured = f"measurement/{run}@1"
    store.record("main", "measurement", run, _data(source, measured), sources=[attempt, done])
    flow = coordinator()
    child, view = continued()
    assert list(view["experimental_feedback"]) == [measured]
    assert set(view["experimental_feedback"][measured]) == {attempt, done}
    c.update(flow, c.send(child, evidence_refs=[measured]), measured)
    flow = coordinator()
    team(7)
    return dict(
        simulated_spawns_and_ownership=True,
        training_submitted=False,
        source="dfd29b9d/prof-3-rank0",
        sha256=trace["input_sha256"],
        events=trace["events"],
        kernel_events=trace["kernel_events"],
        inventory_source=f"0e92b06b:r43 ({profile})",
        input_modules=len(inventory["modules"]),
        initial_dispatches=initial,
        model_units=targets,
        researcher=owner,
        investigation=issue,
        turns=["initial", "by_candidate", "by_session", failed, proof, "baseline_audit", measured],
        duplicate_returns=0,
        unrelated_returns=0,
    )


def run(folder):
    if not __debug__:
        raise RuntimeError("this verification requires Python assertions")
    folder = Path(folder).resolve(strict=True)
    trace = folder / "work/search/profiles/prof-3-rank0.json.gz"
    if trace.resolve(strict=True) != trace:
        raise ValueError("unexpected symlink")
    with (
        _offline(folder / "work") as source,
        _offline(folder / "inventory-live/work") as replay,
        TemporaryDirectory(prefix="hle-researchers-") as td,
        pytest.MonkeyPatch.context() as env,
    ):
        assert source.execute("SELECT session FROM tr_scope").fetchall() == [("dfd29b9d",)]
        assert replay.execute("SELECT session FROM tr_scope").fetchall() == [("0e92b06b",)]
        [(raw,)] = replay.execute("SELECT data FROM records WHERE revision=43 AND kind='worker'")
        receipt = json.loads(raw)
        assert receipt["status"] == "DONE"
        inventory = receipt["handoff"]
        assert len(inventory["modules"]) == 15
        [profile] = inventory["evidence_refs"]
        inventory["sha256"] = _data(replay, profile)["input_sha256"]
        root = Path(td).resolve()
        shutil.copyfile(trace, root / "rank0.json.gz")
        return _replay(root, env, source, inventory)


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), indent=2, ensure_ascii=False))
