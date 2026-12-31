"""Layered dispatch and closed-loop returns over the native TrainingRSI ledger."""

import json
import sys
import time

import pytest

from . import test_continuity as c, test_workflow as w
from flagscale_agent.react.guard import GuardContext
from flagscale_agent.react.training.loop_guards import TrainingEvidenceGuard
from flagscale_agent.react.training.tools import Research
from flagscale_agent.react.training.workflow import Workflow

agent = w.agent
flow = w.flow
TASK = w.TASK.replace("自动分工", "分层研究")
MESSAGES = [{"role": "user", "content": TASK}]


@pytest.fixture
def layered(flow):
    rt = flow.rt
    rt.workflow = Workflow.bind(rt, flow.tools, MESSAGES)
    assert rt.workflow.layered and not rt.workflow.bootstrap
    return rt.workflow


def profile(flow, **extra):
    return flow.rt.store.record(
        "main",
        "profile",
        "real",
        dict(
            action="step",
            graph_id="capture",
            rows=[
                dict(layer="layers.0.moe", kernel="gemm", dur=11),
                dict(layer="layers.1.moe", kernel="gemm", dur=10),
                dict(layer="layers.2.attention", kernel="attn", dur=9),
            ],
        )
        | extra,
    )


def test_persistent_subjects_and_explicit_supplements(layered):
    s = layered.rt.store
    capture = w.observation(layered, failed=False, purpose="profile")
    assert layered.deliver([capture], {}, False)["profile_intake"]["capture"] == capture["ref"]
    assert not layered.tools.calls
    ref = profile(layered)
    c.update(layered, ref)
    tasks = layered.status()["investigations"]
    assert len(tasks) == 5
    assert {r["lane"]["axis"] for r in tasks} == {"distributed", "model", "kernel"}
    assert all("submit" not in a["constraints"] for a in layered.tools.calls)
    restored = Workflow.bind(layered.rt, layered.tools, MESSAGES)
    restored.deliver([], {}, True)
    assert len(layered.tools.calls) == 5
    result = json.loads(
        Research(layered.rt).execute(
            "survey",
            ref=ref,
            modules=["layers.9.moe", "embedding"],
            kernels=["attn", {"name": "gemm", "shape": [64]}],
        )
    )
    assert len(result["created"]) == 2
    assert len(layered.tools.calls) == 7
    assert not restored.survey(ref=ref, modules=["embedding"])["created"]
    assert s.current("profile/real") == ref


def test_no_spawn_on_counterfactual_or_worker_analysis(layered):
    ref = profile(layered, counterfactual=True)
    other = layered.rt.store.record(
        "child", "profile", "private", dict(action="step", graph_id="c")
    )
    c.update(layered, ref, other)
    assert not layered.tools.calls
    for r in (ref, other):
        with pytest.raises(ValueError):
            layered.survey(ref=r, modules=["test"])


def test_discovery_handoff_expands_exact_axis_without_manual_survey(layered, tmp_path, monkeypatch):
    capture = profile(layered, rows=[])
    c.update(layered, capture)
    assert len(layered.tools.calls) == 3
    model = c.launch(layered, monkeypatch, tmp_path, index=1)
    kernel = c.launch(layered, monkeypatch, tmp_path, index=2)
    for child in (model, kernel):
        assert c.receive(child)["research_subject"]["target"] is None
    for bad in (
        {},
        {"modules": []},
        {"modules": ["moe"], "inventory_gap": "unknown"},
        {"kernels": ["gemm"]},
        {"modules": [""]},
        {"modules": [{"name": "attn"}]},
    ):
        with pytest.raises(ValueError):
            c.protocol.validate(model.store, model.actor, c.packet(evidence_refs=[capture], **bad))
    with pytest.raises(ValueError, match="assigned profile"):
        c.protocol.validate(model.store, model.actor, c.packet(modules=["moe"]))
    original = c.protocol.validate(model.store, model.actor, c.packet(), current=False)
    assert "modules" not in original
    proof = c.authored(model, "evidence", "labels", {"summary": "trace and source"}, [capture])
    receipt = c.send(
        model,
        evidence_refs=[capture, proof],
        outputs=[proof],
        modules=["layers.0.moe", "layers.1.moe", "head"],
    )
    c.update(layered, receipt)
    assert len(layered.tools.calls) == 5
    first = c.launch(layered, monkeypatch, tmp_path, index=3)
    assert first.grant is None and first.research_target == "layers.*.moe"
    view = c.receive(first)
    assert {capture, proof} <= view["records"].keys() and "handoffs" not in view
    with pytest.raises(ValueError, match="only a discovery"):
        c.protocol.validate(first.store, first.actor, c.packet(modules=["recursive"]))
    done = c.send(first)
    c.update(layered, done)
    more = c.send(kernel, evidence_refs=[capture], kernels=["gemm", "gemm"])
    c.update(layered, more)
    assert len(layered.tools.calls) == 6
    assert c.launch(layered, monkeypatch, tmp_path).research_target == "gemm"
    assert not layered.survey(ref=capture, modules=["layers.9.moe"], kernels=["gemm"])["created"]
    Workflow.bind(layered.rt, layered.tools, MESSAGES).deliver([], {}, True)
    assert len(layered.tools.calls) == 6


@pytest.mark.parametrize("status", ["gap", "failed", "revised", "resume"])
def test_only_accepted_current_inventories_spawn(layered, tmp_path, monkeypatch, status):
    s = layered.rt.store
    capture = profile(layered, rows=[])
    c.update(layered, capture)
    child = c.launch(layered, monkeypatch, tmp_path, index=1)
    c.receive(child)
    if status == "gap":
        receipt = c.send(child, inventory_gap="no module evidence; collect ranges")
    else:
        receipt = c.send(child, evidence_refs=[capture], modules=["head"])
    if status == "failed":
        row = s.lookup(receipt)
        s.record(
            "runtime",
            "worker",
            child.actor,
            dict(row["data"], status="REJECTED"),
            sources=[f"delegation/{child.actor}@1"],
            expected=1,
        )
    if status == "revised":
        s.record("main", "profile", "real", dict(action="summary", graph_id="other"), expected=1)
    restored = Workflow.bind(layered.rt, layered.tools, MESSAGES)
    restored.deliver([], {}, True)
    restored.deliver([], {}, True)
    assert len(layered.tools.calls) == (4 if status == "resume" else 3)


def test_late_result_after_reopen_without_manual_watch(layered, tmp_path, monkeypatch):
    s = layered.rt.store
    capture = profile(layered)
    c.update(layered, capture)
    n = len(layered.tools.calls)
    child = c.launch(layered, monkeypatch, tmp_path, index=1)
    assert child.research_layer == "model" and child.managed_research
    guard = TrainingEvidenceGuard(child)
    assert "模型研究" in guard.check_pre(GuardContext()).message
    assert not guard.check_pre(GuardContext())
    view = c.receive(child)
    assert capture in view["records"] and "research_methods" in view
    products = [c.authored(child, "candidate", k, dict(title=k, changes=k)) for k in ["A", "B"]]
    receipt = c.send(child)
    assert set(s.lookup(receipt)["data"]["handoff"]["watch"]) == set(products)
    unrelated = c.outcome(s, "control", [capture])
    c.update(layered, receipt, unrelated)
    assert len(layered.tools.calls) == n
    hit = c.outcome(s, "first", [products[0]])
    c.update(layered, hit)
    assert len(layered.tools.calls) == n + 1
    back = c.launch(layered, monkeypatch, tmp_path)
    assert back.issue == child.issue and back.research_layer == "model" and back.grant is None
    view = c.receive(back)
    assert hit in view["experimental_feedback"] and unrelated not in view["records"]
    report = c.send(back, evidence_refs=[hit])
    c.update(layered, report)
    second = c.outcome(s, "second", [products[1]], kind="failed")
    c.update(layered, second)
    assert len(layered.tools.calls) == n + 2
    last = c.launch(layered, monkeypatch, tmp_path)
    assert last.issue == child.issue
    assert second in c.receive(last)["experimental_feedback"]
    done = c.send(last)
    layered.deliver([s.lookup(done)], {}, True)
    assert len(layered.tools.calls) == n + 2


def test_successful_diagnostic_returns_writeup_once_to_owning_lane(layered, monkeypatch, tmp_path):
    store = layered.rt.store
    c.update(layered, profile(layered))
    n = len(layered.tools.calls)
    child = c.launch(layered, monkeypatch, tmp_path, index=1)
    c.receive(child)
    point = c.authored(child, "point", "routing", {"title": "routing"})
    c.update(layered, c.send(child, outputs=[point]))
    run = store.record(
        "main",
        "attempt",
        "split",
        dict(purpose="diagnostic", endpoints=["a", "b"]),
        sources=[point],
    )
    done = store.record(
        "observer",
        "settled",
        "split",
        {"receipts": {node: {"exit_code": 0} for node in ["a", "b"]}},
        sources=[run],
    )
    c.update(layered, done)
    assert len(layered.tools.calls) == n
    result = store.record("main", "evidence", "splits", {"summary": "counts"}, sources=[run, done])
    c.update(layered, result)
    assert len(layered.tools.calls) == n + 1
    back = c.launch(layered, monkeypatch, tmp_path)
    assert back.issue == child.issue and back.research_layer == "model"
    view = c.receive(back)
    assert view["experimental_feedback"] == {result: [done, run]}
    assert {point, result, run, done} <= view["records"].keys()
    c.update(layered, c.send(back, evidence_refs=[result]))
    more = store.record("main", "evidence", "other", {"summary": "details"}, sources=[run, done])
    c.update(layered, more)
    Workflow.bind(layered.rt, layered.tools, MESSAGES).deliver([], {}, True)
    assert len(layered.tools.calls) == n + 1


@pytest.mark.parametrize("binding", ["current", "peer_only", "external", "queued_correction"])
@pytest.mark.parametrize("kind", ["point", "candidate", "prediction"])
def test_recheck_self_edited_question_without_stale_peer(
    layered, monkeypatch, tmp_path, binding, kind
):
    from flagscale_agent.react.multi_agent.spawn import MAX_CONCURRENT

    s = layered.rt.store
    c.update(layered, profile(layered))
    n = len(layered.tools.calls)
    child = c.launch(layered, monkeypatch, tmp_path, index=1)
    c.receive(child)
    first = c.authored(child, "question", "q", {"question": "original"})
    peer = c.authored(child, kind, "peer", {"title": "old claim"}, [first])
    head = s.record(
        child.actor,
        "question",
        "q",
        {"question": "updated"},
        expected=1,
        sources=[first, f"delegation/{child.actor}@1"],
    )
    receipt = c.send(child, outputs=[head, peer])
    c.update(layered, receipt)
    assert c.focus.card(s, receipt)["revised_inputs"] == {first: head}
    if binding == "queued_correction":
        monkeypatch.setattr(layered.rt.ledger, "active_ids", lambda: list(range(MAX_CONCURRENT)))
    if binding == "external":
        head = s.record("main", "question", "q", {}, expected=2, sources=[head])
    run = s.record(
        "main",
        "attempt",
        "split",
        dict(purpose="diagnostic", endpoints=["n"]),
        sources=[peer] if binding == "peer_only" else [head, peer],
    )
    done = s.record(
        "observer", "settled", "split", {"receipts": {"n": {"exit_code": 0}}}, sources=[run]
    )
    c.update(layered, done)
    result = s.record("main", "evidence", "splits", {"summary": "counts"}, sources=[run, done])
    c.update(layered, result)
    if binding == "queued_correction":
        s.record("main", "question", "q", {}, expected=2, sources=[head])
        monkeypatch.setattr(layered.rt.ledger, "active_ids", lambda: [])
        layered.deliver([], {}, True)
    if binding != "current":
        assert len(layered.tools.calls) == n
        return
    assert len(layered.tools.calls) == n + 1
    view = c.receive(c.launch(layered, monkeypatch, tmp_path))
    assert view["experimental_feedback"] == {result: [done, run]}
    assert view["handoffs"][0]["revised_inputs"] == {first: head}
    assert head in view["records"] and peer not in view["records"]
    assert "old claim" not in str(view) and "unverified explanation" not in str(view)


def test_independently_tested_self_edits_do_not_require_a_joint_experiment(
    layered, monkeypatch, tmp_path
):
    s = layered.rt.store
    c.update(layered, profile(layered))
    child = c.launch(layered, monkeypatch, tmp_path, index=1)
    c.receive(child)
    heads, outputs = [], []
    for name in ("latency", "capacity"):
        first = c.authored(child, "question", name, {"question": name})
        outputs.append(c.authored(child, "point", name, {"title": name}, [first]))
        heads.append(
            s.record(
                child.actor,
                "question",
                name,
                {"question": "updated"},
                expected=1,
                sources=[first, f"delegation/{child.actor}@1"],
            )
        )
    c.update(layered, c.send(child, outputs=outputs + heads))
    for i, head in enumerate(heads):
        hit = c.outcome(s, f"trial{i}", [head])
        c.update(layered, hit)
        back = c.launch(layered, monkeypatch, tmp_path)
        view = c.receive(back)
        assert hit in view["experimental_feedback"]
        assert set(heads) & set(view["sources"]) == {head}
        c.update(layered, c.send(back, evidence_refs=[hit]))


def test_real_worker_processes_use_native_roles_and_reopen(agent, tmp_path):
    """Only the LLM is a test double. Workers really launch and report."""
    w.pasted.paste(agent, TASK)
    rt = agent._training
    rt.ensure()
    rt.research_guard = None
    child = tmp_path / "child"
    child.write_text(
        f"#!{sys.executable}\n"
        + """
import json,os,sys
from pathlib import Path
from unittest.mock import Mock
from flagscale_agent.react.agent import WorkerAgent
from flagscale_agent.react.config import AgentConfig
class Finished(BaseException):
    pass
a=WorkerAgent(AgentConfig(provider="openai", api_key="unused"), _provider=Mock())
def respond(messages,*args,**kwargs):
    rt=a._training
    assert rt.managed_research and rt.grant is None
    assert os.environ["FLAGSCALE_SKILL_ROLE"]=="training-rsi/researcher"
    assert "可选研究方法" in str(messages)
    out=Path(os.environ["FLAGSCALE_OUTPUT_DIR"])/"REPORT.md"
    event=next(m for m in reversed(a.history.messages) if m.get("_training_event"))
    view=json.loads(event["content"].partition(chr(10))[2])
    tool=a.tool_registry.execute
    packet=dict(hypothesis="producer",uncertainty="overlap",next_test="verify",outputs=[],evidence_refs=[])
    if rt.research_layer=="model" and rt.research_target is None:
        packet["modules"]=["layers.0.moe","layers.1.moe"]
        packet["evidence_refs"]=["profile/cap@1"]
    if rt.research_layer=="kernel" and rt.research_target is None:
        packet["inventory_gap"]="capture has no event labels"
    if view.get("handoffs"):
        assert rt.research_layer=="distributed" and "measurement/result@1" in view["records"]
        packet["evidence_refs"]=["measurement/result@1"]
        out.write_text("rechecked")
    else:
        if rt.research_layer=="distributed":
            answer=tool("research", action="candidate",id="sample",data={"title":"producer","changes":"copies"})
            assert "ref" in json.loads(answer), answer
        out.write_text(rt.research_layer)
    answer=tool("report_result",summary=out.read_text(),handoff=packet,files_written=[str(out)])
    assert not answer.startswith("ERROR"),answer
    raise Finished
a._kernel.deps.call_llm_fn=respond
try:
    a.run(single_shot_query=sys.argv[-1])
except Finished:
    pass
finally:
    a._kernel.deps.display.thinking_clear()
"""
    )
    child.chmod(0o700)
    rt.store.record("main", "profile", "cap", dict(action="summary", graph_id="g"))

    def collect(n):
        limit = time.monotonic() + 30
        while time.monotonic() < limit:
            batch = rt.deliver(agent.history)
            rt.acknowledge(batch)
            items = rt.workflow.status()["investigations"]
            if len(items) == n and all(i.get("worker_status") == "DONE" for i in items):
                return items
            if not items or any(
                i.get("error") or i.get("worker_status") in ("FAILED", "REJECTED") for i in items
            ):
                break
            time.sleep(0.05)
        logs = [p.read_text()[-700:] for p in rt.session_dir.glob("subagents/*/worker.log")]
        pytest.fail(str((items, logs)))

    result = collect(4)
    assert {i["lane"]["axis"] for i in result} == {"distributed", "model", "kernel"}
    assert {i["lane"]["target"] for i in result if i["lane"]["axis"] == "model"} == {
        None,
        "layers.*.moe",
    }
    c.outcome(rt.store, "result", ["candidate/sample@1"])
    resumed = collect(5)
    [repeat] = [i for i in resumed if i["ref"].startswith("workflow/return-")]
    assert repeat["lane"]["axis"] == "distributed"


def test_capture_to_replay_continues_same_subject_only(layered, monkeypatch, tmp_path):
    s = layered.rt.store
    capture = w.observation(layered, failed=False, purpose="profile")["ref"]
    source = s.record(
        "main", "profile", "partial", dict(action="summary", graph_id="g"), sources=[capture]
    )
    c.update(layered, source)
    original = c.launch(layered, monkeypatch, tmp_path, index=0)
    report = c.send(original)
    c.update(layered, report)
    assert len(layered.tools.calls) == 3
    replay = s.record(
        "main", "profile", "complete", dict(action="replay", graph_id="g"), sources=[capture]
    )
    c.update(layered, replay)
    assert len(layered.tools.calls) == 4
    back = c.launch(layered, monkeypatch, tmp_path)
    assert back.issue == original.issue
    assert replay in c.receive(back)["experimental_feedback"]
    done = c.send(back)
    c.update(layered, done, replay)
    assert len(layered.tools.calls) == 4
    linked = s.record(
        "main", "profile", "corrected", dict(action="step", graph_id="g2"), sources=[replay]
    )
    c.update(layered, linked)
    assert len(layered.tools.calls) == 5
    assert layered.tools.calls[-1]["constraints"]["investigation"] == original.issue


def test_explicit_retry_only_when_spawn_did_not_commit(layered):
    execute = layered.tools.execute
    layered.tools.execute = lambda *a, **k: "failed before handing off"
    ref = profile(layered)
    c.update(layered, ref)
    assert {r["status"] for r in layered.status()["investigations"]} == {"dispatch_error"}
    layered.tools.execute = execute
    assert len(layered.survey(ref=ref)["created"]) == 5
    assert not layered.survey(ref=ref)["created"]
    assert len(layered.tools.calls) == 5


def test_delayed_local_capture_ignores_failed_jobs_and_invalid_files(layered):
    import gzip

    root = layered.rt.store.root
    folder = root / "search/profiles"
    folder.mkdir()
    trace = gzip.compress(
        json.dumps([dict(ph="X", cat="kernel", name="matmul", ts=1, dur=3)]).encode()
    )
    wrong = w.observation(layered, name="bad", failed=True, purpose="profile")
    (folder / "bad-rank0.json.gz").write_bytes(trace)
    x = w.observation(layered, name="good", failed=False, purpose="profile")
    layered.deliver([wrong, x], {}, False)
    assert not layered.tools.calls
    path = folder / "good-rank0.json.gz"
    path.write_bytes(trace[:14])
    layered.deliver([], {}, False)
    assert x["ref"] in layered.status()["capture_import_errors"]
    assert not layered.tools.calls
    path.write_bytes(trace)
    layered.deliver([], {}, False)
    assert len(layered.tools.calls) == 3
    layered.deliver([], {}, True)
    assert len(layered.tools.calls) == 3
    assert all(x["ref"] in r["constraints"]["sources"] for r in layered.tools.calls)


def test_researcher_explicit_device_grant_is_limited_to_named_microbenchmarks(layered, monkeypatch):
    from flagscale_agent.react.training import observer

    store = layered.rt.store
    store.delegate("local", {"role": "researcher", "investigation": "probe"}, "short local check")
    grant = dict(owner="ticket", devices=["gpu"], endpoints=["node"], attempts=["one"])
    spec = dict(id="one", owner="ticket", devices=["gpu"], endpoints=["node"])
    for purpose in ("training", "profile", "diagnostic"):
        with pytest.raises(ValueError, match="microbenchmark"):
            observer.submit(
                store, "local", "probe", "false", dict(spec, purpose=purpose), {}, grant=grant
            )
    micro = dict(spec, purpose="microbenchmark")
    with pytest.raises(ValueError, match="microbenchmark"):
        observer.submit(
            store,
            "local",
            "probe",
            "false",
            micro,
            {},
            grant={k: v for k, v in grant.items() if k != "attempts"},
        )

    def verify(*args):
        raise RuntimeError("lease check reached")

    monkeypatch.setattr(observer, "verify", verify)
    with pytest.raises(RuntimeError, match="lease check reached"):
        observer.submit(store, "local", "probe", "false", micro, {}, grant=grant)
