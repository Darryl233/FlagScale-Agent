"""Real local ledger, contracts and context delivery with a deterministic spawn adapter."""

import json
import sys
import time
from types import SimpleNamespace

import pytest

from . import test_workflow as base
from flagscale_agent.react.training import continuity, focus, protocol
from flagscale_agent.react.training.runtime import TrainingRuntime
from flagscale_agent.react.training.tools import Research
from flagscale_agent.react.training.workflow import Workflow

flow = base.flow
agent = base.agent
TASK = [{"role": "user", "content": base.TASK.replace("自动分工", "问题研究")}]


@pytest.fixture
def study(flow):
    rt = flow.rt
    rt.workflow = Workflow.bind(rt, flow.tools, TASK)
    assert rt.workflow and not rt.workflow.bootstrap
    return rt.workflow


def launch(study, monkeypatch, tmp_path, *, index=-1, **request):
    if request:
        reply = study.investigate(**request)
        assert reply["status"] == "dispatched"
    count = len(study.tools.calls)
    actor = f"{(index % count) + 1:012x}"
    c = study.tools.calls[index]["constraints"]
    with monkeypatch.context() as env:
        env.setenv("FLAGSCALE_TASK_ID", actor)
        env.setenv("FLAGSCALE_TRAINING_SESSION", study.rt.session)
        ledger = SimpleNamespace(
            get=lambda _: SimpleNamespace(contract=SimpleNamespace(constraints=c))
        )
        return TrainingRuntime(tmp_path / actor, ledger)


def receive(child):
    history = []
    batch = child.deliver(history)
    child.acknowledge(batch)
    if history:
        [entry] = history
        return json.loads(entry["content"].partition("\n")[2])
    return {}


def authored(child, kind, name, data, sources=()):
    return child.store.record(
        child.actor,
        kind,
        name,
        data,
        issue=child.issue,
        sources=[*sources, f"delegation/{child.actor}@1"],
    )


def packet(**extra):
    return dict(
        dict(
            hypothesis="queue delay",
            uncertainty="hidden overlap",
            next_test="change producer",
            evidence_refs=[],
            outputs=[],
            watch=[],
        ),
        **extra,
    )


def send(child, **extra):
    native = SimpleNamespace(
        parameters={"properties": {}, "required": ["summary"]}, execute=lambda **kw: kw["summary"]
    )
    tool = protocol.ResearchReturn(native, child)
    assert native.parameters["required"] == ["summary"]
    raw = tool.execute("unverified explanation", handoff=packet(**extra))
    assert not raw.startswith("ERROR"), raw
    decoded = protocol.unpack(child.store, child.actor, raw)
    assert "handoff" in decoded
    return child.store.record(
        "runtime",
        "worker",
        child.actor,
        dict(status="DONE", **decoded),
        sources=[f"delegation/{child.actor}@1"],
    )


def outcome(s, run, sources, kind="measurement"):
    attempt = s.record("main", "attempt", run, {"purpose": "training"}, sources=sources)
    done = s.record(
        "observer",
        "settled",
        run,
        {"receipts": {"node": {"exit_code": int(kind == "failed")}}},
        sources=[attempt],
    )
    if kind == "failed":
        return done
    if kind == "measurement":
        return s.record(
            "main",
            "measurement",
            run,
            dict(
                attempt=run,
                settled=done,
                workload_complete=True,
                metric="step_ms",
                value=19,
                unit="ms",
            ),
            sources=[attempt, done],
        )
    return s.record(
        "main", "profile", run, dict(action=kind, graph_id=run, attempt=run), sources=[done]
    )


def update(study, *refs):
    return study.deliver([study.rt.store.lookup(ref) for ref in refs], {}, False)


def test_only_agent_opens_questions_no_role_cascade(study):
    s = study.rt.store
    event = base.observation(study, "oom")
    study.deliver([event], {event["ref"]: base.FAILURE}, False)
    obs = outcome(s, "aligned", [])
    graph = outcome(s, "source", [], "summary")
    update(study, obs, graph)
    assert not study.tools.calls
    for name in ("comm", "recompute"):
        study.investigate(goal=name, investigation=name, sources=[graph])
    a, b = study.tools.calls
    assert a["output_ptr"] != b["output_ptr"]
    assert [x["constraints"]["role"] for x in (a, b)] == ["researcher"] * 2
    assert all("submit" not in x["constraints"] for x in (a, b))


@pytest.mark.parametrize("kind", ["measurement", "failed", "step", "summary", "build", "replay"])
def test_exact_delayed_feedback_survives_restarts_and_stays_read_only(
    study, monkeypatch, tmp_path, kind
):
    s = study.rt.store
    shared = outcome(s, "reference", [])
    child = launch(
        study,
        monkeypatch,
        tmp_path,
        goal="producer or consumer?",
        investigation="latency",
        sources=[shared],
    )
    receive(child)
    cand = authored(child, "candidate", "ours", {"changes": "edit source"})
    pred = authored(child, "prediction", "ours", {"metrics": {"step_ms": 21}}, [cand])
    authored(child, "checkpoint", child.actor, {"summary": "unshared scratchpad"})
    worker = send(child, outputs=[cand, pred], evidence_refs=[shared], watch=[cand])
    sibling = outcome(s, "sibling", [shared])
    update(study, worker, sibling)
    assert len(study.tools.calls) == 1
    result = outcome(s, "ours", [cand, pred, shared], kind)
    update(study, result)
    again = Workflow.bind(study.rt, study.tools, TASK)
    again.deliver([], {}, True)
    update(again, result)
    assert len(study.tools.calls) == 2
    [old, new] = study.tools.calls
    c = new["constraints"]
    assert new["output_ptr"] != old["output_ptr"] and "submit" not in c
    assert c["role"] == "researcher" and c["investigation"] == "latency"
    assert {worker, cand, pred, result, "attempt/ours@1"} <= set(c["sources"])
    assert sibling not in c["sources"]
    successor = launch(study, monkeypatch, tmp_path)
    view = receive(successor)
    assert view["handoffs"][0]["handoff"]["hypothesis"] == "queue delay"
    assert view["research_line"]["prediction"] == pred and result in view["records"]
    assert "unshared scratchpad" not in str(view) and sibling not in str(view)
    with pytest.raises(ValueError, match="private"):
        successor.store.history("checkpoint/" + child.actor)
    assert not receive(successor)
    assert worker in [r["ref"] for r in again.status()["unaddressed"]]
    # No more watches. A further measurement may not resurrect the initial subscription.
    last = send(successor, evidence_refs=[result])
    update(again, last, outcome(s, "another", [cand]))
    assert len(study.tools.calls) == 2


def test_live_and_then_three_generations_without_context_or_grant_leak(
    study, monkeypatch, tmp_path
):
    s = study.rt.store
    shared = outcome(s, "base", [])
    child = launch(study, monkeypatch, tmp_path, goal="test", investigation="q", sources=[shared])
    receive(child)
    for step in range(3):
        cand = authored(child, "candidate", f"c{step}", {"title": f"new code {step}"})
        receive(child)
        foreign = outcome(s, f"other{step}", [shared])
        assert not receive(child)
        run = outcome(s, f"test{step}", [shared, cand])
        update(study, run)
        assert len(study.tools.calls) == step + 1
        live = receive(child)
        assert list(live["experimental_feedback"]) == [run]
        assert foreign not in str(live) and live["records"][run]["value"] == 19
        worker = send(child, outputs=[cand], watch=[cand])
        update(study, worker)
        assert len(study.tools.calls) == step + 2
        child = launch(study, monkeypatch, tmp_path)
        view = receive(child)
        assert view["investigation"] == "q" and len(view["handoffs"]) == 1
        assert view["research_line"]["candidate"] == cand and child.grant is None
        assert f"new code {step - 1}" not in str(view)
        child.recover = True
        assert receive(child)["research_line"] == view["research_line"]


@pytest.mark.parametrize("when", ["before", "queued", "in_flight"])
def test_stale_branches_do_not_propagate(study, tmp_path, monkeypatch, when):
    from flagscale_agent.react.multi_agent.spawn import MAX_CONCURRENT

    s = study.rt.store
    source = s.record("main", "evidence", "step", {"summary": "initial"})
    child = launch(study, monkeypatch, tmp_path, goal="check", sources=[source])
    c = authored(child, "candidate", "ours", {"changes": "candidate"}, [source])
    worker = send(child, outputs=[c], watch=[c])
    result = outcome(s, "ours", [c])
    if when == "queued":
        monkeypatch.setattr(study.rt.ledger, "active_ids", lambda: list(range(MAX_CONCURRENT)))
    if when != "before":
        update(study, worker, result)
    s.record("main", "evidence", "step", {"summary": "corrected"}, expected=1)
    monkeypatch.setattr(study.rt.ledger, "active_ids", lambda: [])
    study.deliver([], {}, True)
    assert "handoff" not in focus.card(s, worker)
    if when == "in_flight":
        assert len(study.tools.calls) == 2
        view = receive(launch(study, monkeypatch, tmp_path))
        assert "unverified explanation" not in str(view) and "research_line" not in view
        assert "revised_inputs" in view["handoffs"][0]
    else:
        assert len(study.tools.calls) == 1


def test_typed_receipts_reject_missing_forged_and_obsolete_claims(study, monkeypatch, tmp_path):
    s = study.rt.store
    source = s.record("main", "evidence", "sample", {"title": "source"})
    child = launch(study, monkeypatch, tmp_path, goal="test", sources=[source])
    own = authored(child, "candidate", "ours", {"changes": "implementation"})
    theirs = s.record("main", "candidate", "other", {"title": "unrelated"})
    for bad in (
        None,
        {},
        packet(extra="bad"),
        packet(evidence_refs=[own]),
        packet(outputs=[theirs]),
        packet(watch=[theirs]),
        packet(watch=[source]),
        packet(outputs=[own], watch=[own], next_test=""),
    ):
        with pytest.raises(ValueError):
            protocol.validate(s, child.actor, bad)
    s.record("main", "evidence", "sample", {"title": "correction"}, expected=1)
    with pytest.raises(ValueError, match="revised"):
        protocol.validate(s, child.actor, packet(evidence_refs=[source]))
    assert protocol.unpack(s, child.actor, "historic report") == {"self_report": "historic report"}
    s.delegate("strict", {"role": "researcher"}, "new", protocol=protocol.VERSION)
    assert "invalid_handoff" in protocol.unpack(s, "strict", "untyped")
    exp = launch(study, monkeypatch, tmp_path, role="experiment", goal="review", sources=[own])
    with pytest.raises(ValueError, match="experiment"):
        protocol.validate(s, exp.actor, packet(watch=[own]))
    assert "ERROR" in Research(exp).execute("candidate", id="x", data={"title": "bad"})


def test_experiment_return_shows_observations_and_reports_kind_errors_together(
    study, monkeypatch, tmp_path
):
    s = study.rt.store
    source = s.record("main", "evidence", "sample", {"title": "source"})
    exp = launch(study, monkeypatch, tmp_path, role="experiment", goal="run", sources=[source])
    native = SimpleNamespace(
        parameters={"properties": {}, "required": ["summary"]}, execute=lambda **kw: kw["summary"]
    )
    tool = protocol.ResearchReturn(native, exp)
    fields = tool.parameters["properties"]["handoff"]["properties"]
    assert {"watch", "watch_purposes"}.isdisjoint(fields)
    assert all(s in fields["evidence_refs"]["description"] for s in ("measurement", "settled"))
    assert "attempt" in fields["outputs"]["description"]
    run = authored(exp, "attempt", "run", {"purpose": "training"})
    observed = authored(exp, "measurement", "m", {"attempt": "run"}, [run])
    error = tool.execute(
        "done", handoff=packet(evidence_refs=[run, observed], outputs=[observed], watch=[observed])
    )
    assert "unexpected record kind: attempt/run@1" in error
    assert "settled" in error and "omit watch" in error
    fixed = packet(evidence_refs=[observed], outputs=[run, observed])
    del fixed["watch"]
    raw = tool.execute("done", handoff=fixed)
    assert protocol.unpack(s, exp.actor, raw)["handoff"]["watch"] == []
    child = launch(study, monkeypatch, tmp_path, goal="interpret", sources=[observed])
    schema = protocol.ResearchReturn(native, child).parameters["properties"]["handoff"]
    assert {"watch", "watch_purposes"} <= schema["properties"].keys()
    with pytest.raises(ValueError) as invalid:
        protocol.validate(s, child.actor, packet(evidence_refs=[run], watch=[observed]))
    assert "evidence_refs: unexpected" in str(invalid.value)
    assert "watch: unexpected" in str(invalid.value)


def test_path_linkage_not_string_matching(study):
    s = study.rt.store
    c = s.record("main", "candidate", "test", {"title": "change"})
    real = outcome(s, "correct", [c])
    other = outcome(s, "other", [])
    fake = s.record(
        "main",
        "measurement",
        "bad",
        dict(attempt="correct", settled="settled/other@1"),
        sources=["attempt/correct@1", "settled/other@1"],
    )
    sim = s.record(
        "main",
        "profile",
        "whatif",
        dict(graph_id="x", action="replay", counterfactual=True),
        sources=["settled/correct@1"],
    )
    rows = s.heads("main")
    assert set(continuity.outcomes(rows, {c})) == {real}
    assert not continuity.outcomes(rows, {other, fake, sim})


def test_reviewed_inflight_result_does_not_reopen_until_fresh_evidence(
    study, tmp_path, monkeypatch
):
    s = study.rt.store
    source = s.record("main", "evidence", "reason", {"summary": "original"})
    child = launch(study, monkeypatch, tmp_path, goal="check", sources=[source])
    c = authored(child, "candidate", "ours", {"changes": "candidate"}, [source])
    first = outcome(s, "first", [c])
    worker = send(child, outputs=[c], evidence_refs=[first], watch=[c])
    update(study, worker, first)
    assert len(study.tools.calls) == 1
    later = outcome(s, "second", [c])
    update(study, later)
    assert len(study.tools.calls) == 2
    assert first not in study.tools.calls[-1]["constraints"]["sources"]
    successor = launch(study, monkeypatch, tmp_path)
    report = send(successor, evidence_refs=[later])
    assert "handoff" in focus.card(s, report)
    fixed = s.record("main", "evidence", "reason", {"summary": "correction"}, expected=1)
    assert focus.card(s, report)["revised_inputs"] == {source: fixed}
    # Explicitly reviewing the corrected observation lets a successor continue.
    repair = launch(study, monkeypatch, tmp_path, goal="recheck", after=report, sources=[fixed])
    latest = send(repair, evidence_refs=[fixed])
    assert "handoff" in focus.card(s, latest)


def test_retired_design_role_cannot_open_an_investigation(study):
    source = study.rt.store.record("main", "evidence", "sample", {"title": "shared"})
    result = Research(study.rt).execute(
        "investigate", role="design", goal="combine", sources=[source]
    )
    assert result.startswith("ERROR") and "role" in result
    assert not study.tools.calls and not study.rt.store.investigations()


def test_researcher_can_own_a_joint_investigation_and_receive_feedback(
    study, tmp_path, monkeypatch
):
    s = study.rt.store
    source = s.record("main", "evidence", "sample", {"title": "shared"})
    local = launch(study, monkeypatch, tmp_path, goal="local", sources=[source])
    c = authored(local, "candidate", "one", {"changes": "source patch"})
    published = send(local, outputs=[c])
    update(study, published)
    assert len(study.tools.calls) == 1
    joint = launch(
        study,
        monkeypatch,
        tmp_path,
        role="researcher",
        goal="combine",
        investigation="joint",
        after=published,
        sources=[c],
    )
    assert joint.issue == "joint" and local.issue != joint.issue
    c2 = authored(joint, "candidate", "combination", {"changes": "joint patch"}, [c])
    worker = send(joint, outputs=[c2], watch=[c2])
    run = outcome(s, "combined", [c2])
    update(study, worker, run)
    assert len(study.tools.calls) == 3
    assert study.tools.calls[-1]["constraints"]["role"] == "researcher"
    assert study.tools.calls[-1]["constraints"]["investigation"] == "joint"


def test_declared_candidate_wins_over_incidental_citation(study):
    s = study.rt.store
    ref = s.record("main", "candidate", "control", {"title": "reference"})
    active = s.record("main", "candidate", "active", {"title": "actual"})
    attempt = s.record("main", "attempt", "run", {"candidate": active}, sources=[ref, active])
    failure = s.record(
        "observer", "settled", "run", {"receipts": {"rank": {"exit_code": 1}}}, sources=[attempt]
    )
    rows = s.heads("main")
    assert continuity.outcomes(rows, {ref}) == {}
    assert continuity.outcomes(rows, {active}) == {failure: [attempt, active]}


@pytest.mark.parametrize("legacy", [True, False])
def test_resumed_delegation_preserves_wire_protocol(study, tmp_path, monkeypatch, legacy):
    rt = study.rt
    c = SimpleNamespace(
        id="resume",
        constraints={"role": "researcher", "investigation": "cross"},
        goal="check overlap",
    )
    if legacy:
        rt.store.delegate(c.id, c.constraints, c.goal)
    env = rt.child_env(c)
    assert rt.child_env(c) == env
    assert len(rt.store.history("delegation/resume")) == 1
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("FLAGSCALE_TASK_ID", c.id)
    ledger = SimpleNamespace(get=lambda _: SimpleNamespace(contract=c))
    restored = TrainingRuntime(tmp_path / "child", ledger)
    assert restored.return_protocol == (None if legacy else protocol.VERSION)
    decoded = protocol.unpack(rt.store, c.id, "legacy prose")
    assert ("invalid_handoff" in decoded) is not legacy


def test_native_researcher_returns_and_resumes_from_actual_ledger(agent, tmp_path):
    """A real worker follows a measurement and two messages without model calls."""
    base.pasted.paste(agent, TASK[0]["content"])
    rt = agent._training
    rt.ensure()
    rt.research_guard = None
    child = tmp_path / "child"
    child.write_text(
        f"#!{sys.executable}\n"
        + """
import json, os, sys
from pathlib import Path
from unittest.mock import Mock
from flagscale_agent.react.agent import WorkerAgent
from flagscale_agent.react.config import AgentConfig

a = WorkerAgent(AgentConfig(provider="openai", api_key="unused"), _provider=Mock())
class Finished(BaseException):
    pass
def respond(messages,*args,**kwargs):
    rt = a._training
    assert rt.grant is None and rt.issue == "latency"
    assert os.environ["FLAGSCALE_SKILL_ROLE"] == "training-rsi/researcher"
    event = next(m for m in reversed(a.history.messages) if m.get("_training_event"))
    view = json.loads(event["content"].partition(chr(10))[2])
    tool = a.tool_registry.execute
    out = Path(os.environ["FLAGSCALE_OUTPUT_DIR"])/"REPORT.md"
    packet = dict(hypothesis="late producer", uncertainty="overlap", next_test="verify", outputs=[], evidence_refs=[])
    turns = [m["_worker_contract"] for m in a.history._full_log if m.get("_worker_contract")]
    assert turns[-1] == rt.actor and turns[0] == view["researcher"]
    if len(turns) > 2:
        assert view["handoffs"] and "why-turn-" + str(len(turns)) in a._mech_original_task()
        assert view["handoffs"][0]["handoff"]["next_test"] == "verify-" + str(len(turns)-1)
        out.write_text("answered-" + str(len(turns)))
    elif not view.get("handoffs"):
        answer = tool("research", action="candidate", id="patch", data={"title":"producer", "changes":"reduce copies"})
        packet["outputs"] = packet["watch"] = [json.loads(answer)["ref"]]
        out.write_text("first")
    else:
        assert view["handoffs"][0]["handoff"]["hypothesis"] == "late producer"
        assert view["records"]["measurement/run@1"]["value"] == 19
        packet["evidence_refs"] = ["measurement/run@1"]
        out.write_text("rechecked")
    packet["next_test"] = "verify-" + str(len(turns))
    result = tool("report_result",summary=out.read_text(),handoff=packet,files_written=[str(out)])
    assert not result.startswith("ERROR"), result
    raise Finished
a._kernel.deps.call_llm_fn = respond
try:
    a.run(single_shot_query=sys.argv[-1])
except Finished:
    pass
finally:
    a._kernel.deps.display.thinking_clear()
"""
    )
    child.chmod(0o700)
    ref = rt.store.record("main", "evidence", "raw", {"summary": "observation"})
    first = rt.workflow.investigate(investigation="latency", goal="test delay", sources=[ref])

    def collect(delegation):
        tid = delegation.partition("/")[2].partition("@")[0]
        limit = time.monotonic() + 20
        while rt.ledger.get(tid).status == "RUNNING" and time.monotonic() < limit:
            time.sleep(0.05)
        address = rt.store.lookup(delegation)["data"]["session_id"]
        assert rt.ledger.get(tid).status == "REPORTED", (
            rt.session_dir / "subagents" / address / "worker.log"
        ).read_text()[-600:]
        batch = rt.deliver(agent.history)
        rt.acknowledge(batch)
        assert rt.ledger.get(tid).status == "DONE"
        return rt.store.history("worker/" + tid)[-1]["data"]

    returned = collect(first["delegation"])
    assert returned["handoff"]["watch"] == ["candidate/patch@1"]
    outcome(rt.store, "run", returned["handoff"]["watch"])
    batch = rt.deliver(agent.history)
    rt.acknowledge(batch)
    limit = time.monotonic() + 15
    while rt.workflow._queued and time.monotonic() < limit:
        time.sleep(0.05)
        rt.acknowledge(rt.deliver(agent.history))
    [other] = [
        r
        for r in rt.workflow.status()["investigations"]
        if r.get("delegation") != first["delegation"]
    ]
    result = collect(other["delegation"])
    assert result["self_report"] == "rechecked" and result["handoff"]["watch"] == []
    assert len(rt.workflow.status()["investigations"]) == 2
    assert rt.store.lookup(other["delegation"])["data"]["session_id"] == first["to"]
    for n, address in enumerate([{"ref": "candidate/patch@1"}, {"to": first["to"]}], 3):
        answer = json.loads(Research(rt).execute("message", message=f"why-turn-{n}", **address))
        assert answer["to"] == first["to"]
        limit = time.monotonic() + 15
        while rt.workflow._queued and time.monotonic() < limit:
            time.sleep(0.05)
            rt.acknowledge(rt.deliver(agent.history))
        ticket = rt.store.history(answer["ref"].partition("@")[0])[-1]["data"]
        assert ticket["status"] == "dispatched", ticket
        result = collect(ticket["delegation"])
        assert result["self_report"] == f"answered-{n}"
    assert [p.name for p in (rt.session_dir / "subagents").iterdir() if p.is_dir()] == [first["to"]]


@pytest.mark.parametrize("first", ["diagnostic", "profile"])
def test_researcher_can_subscribe_by_declared_purpose(study, monkeypatch, tmp_path, first):
    s = study.rt.store
    child = launch(
        study,
        monkeypatch,
        tmp_path,
        goal="explain latency",
        investigation="latency",
        sources=[outcome(s, "baseline", [])],
    )
    receive(child)
    q = authored(child, "question", "latency", {"question": "where is the time spent?"})
    for bad in ("training", ["unknown"], ["training", {}], [], None):
        with pytest.raises(ValueError, match="watch_purposes"):
            protocol.validate(s, child.actor, packet(outputs=[q], watch=[q], watch_purposes=bad))
    with pytest.raises(ValueError, match="watch_purposes"):
        protocol.validate(s, child.actor, packet(watch_purposes=["training"]))

    worker = send(child, outputs=[q], watch=[q], watch_purposes=["training", "microbenchmark"])
    run = s.record("main", "attempt", "first", dict(purpose=first), sources=[q])
    failed = s.record(
        "observer", "settled", "first", {"receipts": {"n": {"exit_code": 1}}}, sources=[run]
    )
    update(study, worker, failed)
    assert len(study.tools.calls) == 1
    again = Workflow.bind(study.rt, study.tools, TASK)
    again.deliver([], {}, True)
    assert len(study.tools.calls) == 1

    measured = outcome(s, "actual", [q])
    update(again, measured)
    assert len(study.tools.calls) == 2
    sources = study.tools.calls[-1]["constraints"]["sources"]
    assert {worker, q, measured} <= set(sources)
    assert run not in sources and failed not in sources
    view = receive(launch(study, monkeypatch, tmp_path))
    assert view["records"]["attempt/actual@1"]["purpose"] == "training"
    assert view["handoffs"][0]["handoff"]["watch_purposes"] == ["training", "microbenchmark"]


def test_legacy_watch_includes_diagnostic_and_does_not_parse_question_text(study):
    s = study.rt.store
    q = s.record("main", "question", "q", {"question": "training or profile?"})
    run = s.record(
        "main", "attempt", "diagnose", {"purpose": "diagnostic", "devices": ["d"]}, sources=[q]
    )
    failure = s.record(
        "observer", "settled", "diagnose", {"receipts": {"n": {"exit_code": 1}}}, sources=[run]
    )
    rows = s.heads("main")
    assert continuity.outcomes(rows, [q]) == {failure: [run]}
    assert continuity.outcomes(rows, [q], purposes=["training"]) == {}
    assert continuity.outcomes(rows, [q], purposes=["diagnostic"]) == {failure: [run]}
    assert focus._details(run, s.lookup(run)["data"])["device_group"]


def test_diagnostic_evidence_needs_unique_matching_run_and_complete_receipts(study):
    s = study.rt.store
    q = s.record("main", "question", "q", {"question": "where?"})
    terminals = {}
    for name, codes in (
        ("ok", [0, 0]),
        ("failed", [0, 1]),
        ("partial", [0]),
        ("empty", []),
        ("missing", [0, None]),
        ("other", [0, 0]),
    ):
        run = s.record(
            "main",
            "attempt",
            name,
            dict(purpose="diagnostic", endpoints=["0", "1"]),
            sources=[] if name == "other" else [q],
        )
        receipts = {str(i): {"exit_code": code} for i, code in enumerate(codes)}
        done = s.record("observer", "settled", name, dict(receipts=receipts), sources=[run])
        terminals[name] = (run, done)
        if name != "ok":
            s.record("main", "evidence", name, {"summary": name}, sources=[run, done])
    run, done = terminals["ok"]
    other, sibling = terminals["other"]
    for i, sources in enumerate(
        ([done], [run], [other, done], [run, sibling], [run, other, done], [run, done, sibling])
    ):
        s.record("main", "evidence", f"ambiguous{i}", {}, sources=sources)
    s.record("child", "evidence", "worker", {}, sources=[run, done])
    failed, failure = terminals["failed"]
    assert continuity.outcomes(s.heads("main"), [q]) == {failure: [failed]}
    ok = s.record("main", "evidence", "valid", {"summary": "finding"}, sources=[run, done, q])
    rows = s.heads("main")
    assert continuity.outcomes(rows, [q], purposes=["training"]) == {}
    assert continuity.outcomes(rows, [q], purposes=["diagnostic"]) == {
        failure: [failed],
        ok: [done, run],
    }


def test_named_inflight_attempt_on_prior_own_edit_survives_final_report(
    study, monkeypatch, tmp_path
):
    s = study.rt.store
    first = s.record("main", "question", "timers", {"judgment": "open"})
    child = launch(study, monkeypatch, tmp_path, goal="trace", sources=[first])
    diag = s.record("main", "attempt", "diag", {"purpose": "diagnostic"}, sources=[first])
    second = s.record("main", "question", "timers", {}, expected=1, sources=[first])
    evidence = authored(child, "evidence", "timing", {"summary": "stats"}, [second])
    job = f"delegation/{child.actor}@1"
    third = s.record(
        child.actor,
        "question",
        "timers",
        {"judgment": "measure"},
        expected=2,
        sources=[job, second, first, evidence],
    )
    result = outcome(s, "ours", [third])
    sibling = outcome(s, "sibling", [third])
    latest = s.record(
        child.actor,
        "question",
        "timers",
        {"judgment": "await data"},
        expected=3,
        sources=[job, third, first, evidence, diag],
    )
    worker = send(child, outputs=[latest, evidence], watch=[diag, "attempt/ours@1"])
    card = focus.card(s, worker)
    assert "revised_inputs" not in card
    assert card["revisions_in_report"][second] == latest
    update(study, worker, result, sibling)
    assert len(study.tools.calls) == 2
    sources = study.tools.calls[-1]["constraints"]["sources"]
    assert worker in sources and result in sources and sibling not in sources


def test_attempt_watch_does_not_cross_contract_or_implicit_revision(study, monkeypatch, tmp_path):
    s = study.rt.store
    first = s.record("main", "question", "dispatch", {"judgment": "open"})
    early = s.record("main", "attempt", "early", {"purpose": "training"}, sources=[first])
    child = launch(study, monkeypatch, tmp_path, goal="trace", sources=[first])
    foreign = s.record("main", "question", "dispatch", {}, expected=1, sources=[first])
    evidence = authored(child, "evidence", "timing", {"summary": "stats"}, [foreign])
    middle = s.record(
        child.actor,
        "question",
        "dispatch",
        {},
        expected=2,
        sources=[foreign, f"delegation/{child.actor}@1"],
    )
    outside = s.record("main", "attempt", "outside", {"purpose": "training"}, sources=[foreign])
    untrusted = s.record("other", "attempt", "other", {"purpose": "training"}, sources=[first])
    skipped = s.record("main", "attempt", "skipped", {"purpose": "training"}, sources=[middle])
    head = s.record(
        child.actor,
        "question",
        "dispatch",
        {},
        expected=3,
        sources=[first, evidence, f"delegation/{child.actor}@1"],
    )
    for ref in (early, outside, untrusted, skipped):
        with pytest.raises(ValueError, match="watch requires"):
            protocol.validate(s, child.actor, packet(outputs=[head], watch=[ref]))
    report = send(child, outputs=[head, evidence])
    assert focus.card(s, report)["revised_inputs"][foreign] == head


def test_question_history_does_not_grant_foreign_basis_or_ignore_unreviewed_peer(
    study, monkeypatch, tmp_path
):
    s = study.rt.store
    initial = s.record("main", "question", "trace", {"judgment": "open"})
    child = launch(study, monkeypatch, tmp_path, goal="test", sources=[initial])
    job = f"delegation/{child.actor}@1"
    external = s.record("main", "question", "trace", {}, expected=1, sources=[initial])
    run = s.record("main", "attempt", "external", {"purpose": "training"}, sources=[external])
    peer = authored(child, "evidence", "peer", {"summary": "not rechecked"}, [external])
    edit = s.record(child.actor, "question", "trace", {}, expected=2, sources=[job, external])
    head = s.record(child.actor, "question", "trace", {}, expected=3, sources=[job, initial, edit])
    with pytest.raises(ValueError, match="watch requires"):
        protocol.validate(s, child.actor, packet(outputs=[head], watch=[run]))
    report = send(child, outputs=[head, peer])
    assert focus.card(s, report)["revised_inputs"] == {external: head}


def test_retired_role_receipt_keeps_provenance_and_reopens_as_research(study):
    s = study.rt.store
    issue = "overlap"
    old = "delegation/old@1"
    s.delegate(
        "old", dict(role="design", investigation=issue), "compare", protocol=protocol.VERSION
    )
    candidate = s.record("old", "candidate", "joint", {}, issue=issue, sources=[old])
    report = json.dumps(
        dict(
            protocol=protocol.VERSION,
            summary="compare interactions",
            handoff=packet(outputs=[candidate], watch=[candidate]),
        )
    )
    worker = s.record(
        "runtime",
        "worker",
        "old",
        dict(status="DONE", **protocol.unpack(s, "old", report)),
        sources=[old],
    )
    assert focus.card(s, worker)["role"] == "design"
    assert focus.request(s, goal="recheck", after=worker)["role"] == "researcher"
    measured = outcome(s, "result", [candidate])
    update(study, worker, measured)
    update(study, measured)
    [call] = study.tools.calls
    c = call["constraints"]
    assert c["role"] == "researcher" and c["investigation"] == issue
    assert {worker, candidate, measured} <= set(c["sources"]) and "submit" not in c
    assert continuity.thread(s.heads("main"), issue, "researcher")["candidate"] == candidate
    assert s.lookup(old)["data"]["role"] == "design"


@pytest.mark.parametrize("requested", [False, True])
def test_retired_queued_role_is_reassigned_before_claim_only(study, requested):
    s = study.rt.store
    source = s.record("main", "evidence", "shared", {"title": "two candidates"})
    key = "focus-old" if requested else "capacity-oom"
    data = dict(status="queued", role="design", source=source, observation={})
    if requested:
        data["request"] = dict(
            role="design", investigation="joint", goal="compare costs", sources=[source]
        )
    queued = s.record("runtime", "workflow", key, data, sources=[source])
    study.deliver([], {}, True)
    study.deliver([], {}, True)
    [call] = study.tools.calls
    c = call["constraints"]
    assert c["role"] == "researcher" and c["sources"] == [source, queued]
    assert "submit" not in c
    if requested:
        assert c["investigation"] == "joint" and "compare costs" in call["goal"]
    assert s.lookup(queued)["data"] == data
    latest = s.history("workflow/" + key)[-1]["data"]
    assert latest["status"] == "dispatched" and latest["role"] == "researcher"


def test_retired_inflight_dispatch_recovers_the_original_contract(study):
    s = study.rt.store
    source = s.record("main", "evidence", "cost", {})
    key = "focus-issued"
    data = dict(status="queued", role="design", source=source, observation={})
    queued = s.record("runtime", "workflow", key, data, sources=[source])
    s.record(
        "runtime",
        "workflow",
        key,
        dict(data, status="dispatching"),
        expected=1,
        sources=[queued],
    )
    s.delegate("old", dict(role="design", sources=[source, queued]), "compare")
    study.deliver([], {}, True)
    assert not study.tools.calls
    latest = s.history("workflow/" + key)[-1]["data"]
    assert latest["status"] == "dispatched" and latest["role"] == "design"
    assert latest["delegation"] == "delegation/old@1"
