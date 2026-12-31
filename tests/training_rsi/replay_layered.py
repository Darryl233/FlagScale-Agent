"""Offline counterfactual for 7cce19e4. No LLM, device, subprocess or live job.

Run python -m tests.training_rsi.replay_layered /path/to/work.
The prefix ends at the actual capture receipt. The only next input is its original
rank-0 file. Later, substitute a simulated researcher as author of the original
inline-s11 treatment, preserving the recorded candidate ID and observed metrics.
"""

import hashlib
import json
import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import test_continuity as c
from .replay import replay
from flagscale_agent.react.guard import GuardContext
from flagscale_agent.react.training.loop_guards import TrainingEvidenceGuard
from flagscale_agent.react.training.workflow import Workflow


def run(root):
    source = (root / "search/state.sqlite").resolve(strict=True)
    capture = "settled/prof1@1"
    with (
        replay(root, "7cce19e4", stop=787, revision=121, redeliver=[capture]) as sim,
        closing(sqlite3.connect(source.as_uri() + "?mode=ro&immutable=1", uri=True)) as db,
    ):
        s = sim.rt.store
        calls = []

        def spawn(name, **spec):
            assert name == "spawn_worker" and "submit" not in spec["constraints"]
            calls.append(spec)
            tid = f"{len(calls):012x}"
            s.delegate(tid, spec["constraints"], spec["goal"], protocol="research/v1")
            return "spawned task " + tid

        tools = SimpleNamespace(execute=spawn, disabled=set(), calls=calls)
        sim.rt.workflow = flow = Workflow.bind(
            sim.rt, tools, [dict(role="user", content=c.base.TASK.replace("自动分工", "分层研究"))]
        )
        assert flow.layered
        view = c.update(flow, capture)
        assert not calls and view["profile_intake"]["capture"] == capture
        trace = Path("search/profiles/prof1-rank0.json.gz")
        (s.root / trace).parent.mkdir()
        shutil.copyfile(root / trace, s.root / trace)
        flow.deliver([], {}, False)
        refs = [r for r in s.heads("main") if r["ref"].startswith("profile/")]
        [original] = refs
        d = original["data"]
        assert d["input_sha256"] == hashlib.sha256((root / trace).read_bytes()).hexdigest()
        assert d["kernel_events"] == 37438 and d["events"] == 787171
        assert len(calls) == 4
        flow.deliver([original], {}, True)
        assert len(calls) == 4
        output = dict(
            events=d["events"],
            kernels=d["kernel_events"],
            sha256=d["input_sha256"],
            cumulative_us=[round(x["inclusive_sum_us"], 2) for x in d["hotspots"]],
            original_author="main",
            simulated_handoffs=True,
            repeat_dispatches=0,
            axes=[],
        )
        guards = {}
        workers = {}
        for i in range(len(calls)):
            with pytest.MonkeyPatch.context() as env:
                env.setenv("FLAGSCALE_TRAINING_ROOT", str(s.root))
                env.setenv("FLAGSCALE_TRAINING_TASK", s.task)
                child = c.launch(flow, env, s.root, index=i)
            guards[i] = g = TrainingEvidenceGuard(child)
            assert g.check_pre(GuardContext()) and not g.check_pre(GuardContext())
            view = c.receive(child)
            assert original["ref"] in view["records"]
            assert view["research_subject"]["axis"] == child.research_layer
            assert "research_methods" in view
            output["axes"].append(child.research_layer)
            workers[i] = child
        assert output["axes"] == ["distributed", "model", "kernel", "kernel"]

        def historical(ref):
            raw = db.execute("select data from records where ref=?", (ref,)).fetchone()[0]
            return json.loads(raw)

        owner = workers[1]
        treatment = "candidate/inline-s11@1"
        item = c.authored(owner, "candidate", "inline-s11", historical(treatment))
        assert item == treatment
        signal = GuardContext(
            tool_name="research",
            tool_args={"action": "candidate"},
            tool_result=json.dumps(dict(ref=item)),
        )
        assert "measure(cost" in guards[1].check_post(signal).message
        assert not guards[1].check_post(signal)
        for child in workers.values():
            if child.research_layer == "model" and child.research_target is None:
                c.send(child, inventory_gap="此回放仅模拟既有候选，未补充模块标记。")
            else:
                c.send(child)

        def deliver_run(job, attach=None):
            data = historical("attempt/" + job + "@1")
            parents = []
            if attach:
                parents.append(attach)
            if pred := data.get("prediction"):
                parents.append(
                    s.record(
                        "main",
                        "prediction",
                        pred.split("/")[1].split("@")[0],
                        historical(pred),
                        sources=parents,
                    )
                )
            attempt = s.record("main", "attempt", job, data, sources=parents)
            done = s.record(
                "observer", "settled", job, historical("settled/" + job + "@1"), sources=[attempt]
            )
            c.update(flow, done)
            return attempt, done

        deliver_run("a2a1")
        assert len(calls) == 4
        attempt, done = deliver_run("s11", item)
        assert len(calls) == 4
        measured = s.record(
            "main", "measurement", "s11", historical("measurement/s11@1"), sources=[attempt, done]
        )
        c.update(flow, measured)
        assert len(calls) == 5
        with pytest.MonkeyPatch.context() as env:
            env.setenv("FLAGSCALE_TRAINING_ROOT", str(s.root))
            env.setenv("FLAGSCALE_TRAINING_TASK", s.task)
            resumed = c.launch(flow, env, s.root)
        assert (
            owner.issue == resumed.issue and resumed.research_layer == "model" and not resumed.grant
        )
        TrainingEvidenceGuard(resumed)
        handoff = c.receive(resumed)
        assert list(handoff["experimental_feedback"]) == [measured]
        assert "settled/a2a1@1" not in handoff["records"]
        receipt = c.send(resumed, evidence_refs=[measured])
        flow.deliver([s.lookup(receipt)], {}, True)
        assert len(calls) == 5
        output.update(
            resumed=measured,
            unrelated_returns=0,
            matching_returns=1,
            resumed_method=handoff.get("research_methods"),
            duplicate_returns=0,
        )
        return output


def replay_methods(path):
    """Re-feed observed tool returns under researcher and coordinator identities."""
    pending = {}
    data = json.loads(Path(path).read_bytes())
    results = []

    def guard(actor):
        return TrainingEvidenceGuard(
            SimpleNamespace(
                actor=actor,
                worker_role="researcher" if actor != "main" else None,
                research_layer="distributed",
                ready=True,
                focused=True,
            )
        )

    researcher, main = guard("simulated"), guard("main")
    for i, message in enumerate(data["messages"]):
        if not isinstance(message["content"], list):
            continue
        for block in message["content"]:
            if block.get("type") == "tool_use" and (
                block.get("name"),
                block["input"].get("action"),
            ) in {("measure", "timers"), ("experiment", "diagnose")}:
                pending[block["id"]] = block
            if block.get("type") != "tool_result" or block.get("tool_use_id") not in pending:
                continue
            call = pending.pop(block["tool_use_id"])
            ctx = GuardContext(
                tool_name=call["name"],
                tool_args=call["input"],
                tool_result=block.get("content", ""),
            )
            hint = researcher.check_post(ctx)
            assert not main.check_post(ctx)
            assert not researcher.check_post(ctx)
            results.append(
                {
                    "index": i,
                    "action": call["input"]["action"],
                    "advice": hint.message if hint else None,
                }
            )
    return {"session": data["session_id"], "results": results}


if __name__ == "__main__":
    output = run(Path(sys.argv[1]).resolve())
    output["method_replays"] = [replay_methods(p) for p in sys.argv[2:]]
    print(json.dumps(output, ensure_ascii=False, indent=2))
