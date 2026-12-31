"""Offline inventory handoff replay at dfd29b9d r166, before the first dispatch.

Run python -m tests.training_rsi.replay_inventory /path/to/work.
Only the ledger prefix and rank-0 trace are historical. Inventory answers and
spawn responses are simulated. No conversation, model, device or live executor.
"""

import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from . import test_continuity as c
from .replay import _restore
from flagscale_agent.react.training.protocol import VERSION
from flagscale_agent.react.training.runtime import TrainingRuntime
from flagscale_agent.react.training.workflow import Workflow

SESSION = "dfd29b9d"
PROFILE = "profile/a3939e27b18e0aad6d3c20c9@1"
REVISION = 166
MODULES = ["layers.0.moe", "layers.1.moe", "layers.0.attention"]
MESSAGES = [dict(role="user", content=c.base.TASK.replace("自动分工", "分层研究"))]


def _branch(source, trace_digest, *, gap=False, restore_first=False):
    with TemporaryDirectory(prefix="inventory-replay-") as td, pytest.MonkeyPatch.context() as env:
        root = Path(td).resolve()
        home = root / ".flagscale"
        [(task,)] = source.execute("SELECT task FROM metadata WHERE format=1")
        env.setenv("FLAGSCALE_HOME", str(home))
        env.setenv("FLAGSCALE_TRAINING_ROOT", str(root))
        env.setenv("FLAGSCALE_TRAINING_TASK", task)
        env.setenv("FLAGSCALE_TASK_ID", "")
        rt = TrainingRuntime(
            home / "sessions" / SESSION,
            ledger=SimpleNamespace(get=lambda _: None, active_ids=lambda: []),
        )
        rt.ensure()
        _restore(rt, source, {PROFILE}, REVISION, [PROFILE])
        store = rt.store
        capture = store.lookup(PROFILE)
        assert capture["data"]["input_sha256"] == trace_digest
        assert capture["data"]["kernel_events"] == 37271
        assert not any(s["axis"] == "model" for s in capture["data"]["subjects"])
        calls = []

        def spawn(name, **spec):
            assert name == "spawn_worker"
            constraints = spec["constraints"]
            assert constraints["role"] == "researcher" and "submit" not in constraints
            calls.append(spec)
            actor = f"{len(calls):012x}"
            store.delegate(actor, constraints, spec["goal"], protocol=VERSION)
            return "spawned task " + actor

        tools = SimpleNamespace(execute=spawn, disabled=set(), calls=calls)
        rt.workflow = flow = Workflow.bind(rt, tools, MESSAGES)
        assert flow.layered
        c.update(flow, PROFILE)
        initial = len(calls)
        assert initial == 4
        workers = [c.launch(flow, env, root, index=i) for i in range(initial)]
        assert sorted(w.research_layer for w in workers) == [
            "distributed",
            "kernel",
            "kernel",
            "model",
        ]
        [owner] = [w for w in workers if w.research_layer == "model"]
        assert owner.research_target is None and PROFILE in c.receive(owner)["records"]
        answer = dict(inventory_gap="missing module labels") if gap else dict(modules=MODULES)
        receipt = c.send(owner, evidence_refs=[PROFILE], **answer)
        if restore_first:
            # Crash boundary after the worker committed, before the parent delivered it.
            rt.workflow = flow = Workflow.bind(rt, tools, MESSAGES)
            flow.deliver([], {}, True)
        else:
            c.update(flow, receipt)

        expected = [] if gap else ["layers.*.attention", "layers.*.moe"]
        targets = []
        for i in range(initial, len(calls)):
            worker = c.launch(flow, env, root, index=i)
            assert worker.research_layer == "model" and worker.grant is None
            assert worker.issue != owner.issue and PROFILE in c.receive(worker)["records"]
            targets.append(worker.research_target)
        assert sorted(targets) == expected
        c.update(flow, PROFILE, receipt)
        rt.workflow = flow = Workflow.bind(rt, tools, MESSAGES)
        flow.deliver([], {}, True)
        assert len(calls) == initial + len(expected)
        return dict(
            simulated_handoff=answer,
            restore_before_intake=restore_first,
            initial_dispatches=initial,
            new_module_targets=sorted(targets),
            duplicate_dispatches=0,
            device_grants=0,
        )


def run(root):
    root = Path(root).resolve(strict=True)
    path = root / "search/state.sqlite"
    trace = root / "search/profiles/prof-3-rank0.json.gz"
    if path.resolve(strict=True) != path or trace.resolve(strict=True) != trace:
        raise ValueError("unexpected symlink")
    if any(Path(f"{path}{suffix}").exists() for suffix in ("-wal", "-journal")):
        raise ValueError("use an offline, checkpointed ledger")
    digest = hashlib.sha256(trace.read_bytes()).hexdigest()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as source:
        assert source.execute("SELECT session FROM tr_scope").fetchall() == [(SESSION,)]
        return dict(
            session=SESSION,
            ledger_prefix=REVISION,
            profile=PROFILE,
            sha256=digest,
            simulated_spawns=True,
            branches=[
                _branch(source, digest),
                _branch(source, digest, restore_first=True),
                _branch(source, digest, gap=True),
            ],
        )


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), indent=2, ensure_ascii=False))
