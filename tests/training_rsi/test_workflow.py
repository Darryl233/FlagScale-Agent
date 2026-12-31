"""No network and no model required. Exercise real ledger writes and native role binding."""

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import test_pasted_roles as pasted
from flagscale_agent.react.training import workflow
from flagscale_agent.react.training.runtime import TrainingRuntime
from flagscale_agent.react.training.tools import Research
from flagscale_agent.react.training.workflow import Workflow, mandate, signals

agent = pasted.agent

TASK = "$training-rsi\n启用 TrainingRSI 自动分工，单次后台委托超时 120 分钟。\n自主研究。"
TEXT = [{"role": "user", "content": TASK}]
UPDATE = {
    "verified": ["receipt_sha256", "argv_sha256", "output_sha256"],
    "reported_progress": {
        "node": {"last_update_event": {"iteration": 2, "updated": True, "line": 18}}
    },
}
FAILURE = {
    **UPDATE,
    "exception_sites": {"node": [{"error": "torch.OutOfMemoryError", "file": "a", "line": 5}]},
}


@pytest.fixture
def flow(tmp_path, monkeypatch):
    for key in tuple(os.environ):
        if key.startswith("FLAGSCALE_"):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("FLAGSCALE_TRAINING_ROOT", str(tmp_path))
    rt = TrainingRuntime(tmp_path / "session")
    rt.ensure()
    calls = []

    def execute(name, **kwargs):
        assert name == "spawn_worker"
        calls.append(kwargs)
        constraints = kwargs["constraints"]
        tid = f"{len(calls):012x}"
        rt.store.delegate(tid, constraints, kwargs["goal"])
        return "spawned task " + tid + " pid=123"

    tools = SimpleNamespace(execute=execute, disabled=set(), calls=calls)
    rt.workflow = Workflow.bind(rt, tools, TEXT)
    return rt.workflow


def observation(flow, name="job", *, failed=True, purpose="training"):
    s = flow.rt.store
    run = s.record("main", "attempt", name, {"jobs": {"node": {}}, "purpose": purpose})
    ref = s.record(
        "observer",
        "settled",
        name,
        {"receipts": {"node": {"exit_code": int(failed)}}},
        sources=[run],
    )
    return {"ref": ref, **s.lookup(ref)}


@pytest.mark.parametrize("failed", [True, False])
def test_wrapper_only_receipts_open_one_read_only_audit_not_attribution(flow, monkeypatch, failed):
    row = observation(flow, failed=failed)
    gap = {"status": "no_recognized_progress"}
    summary = dict(verified=UPDATE["verified"], training_output=gap)
    monkeypatch.setattr(
        "flagscale_agent.react.training.workflow.signal_summary", lambda *_: summary
    )
    result = flow.deliver([row], {row["ref"]: summary} if failed else {}, False)
    assert result["training_output"] == {row["ref"]: gap}
    other = observation(flow, name="retry", failed=failed)
    flow.deliver([other], {other["ref"]: summary}, False)
    [audit] = flow.tools.calls
    assert audit["constraints"]["role"] == "experiment"
    assert "submit" not in audit["constraints"] and row["ref"] in audit["constraints"]["sources"]
    assert not flow.rt.store.history("workflow/update")
    assert not signals(dict(summary, diagnostic_error="tampered"), failed)


@pytest.mark.parametrize("authorized", [False, True])
def test_repeated_transport_errors_get_a_read_only_comparison_only_on_request(flow, authorized):
    clause = "同组不同作业重复报告相同传输调用错误时，自动委托只读核查。"
    task = TASK + "\n" + (clause if authorized else "```\n" + clause + "\n```")
    flow = Workflow.bind(flow.rt, flow.tools, [dict(role="user", content=task)])
    s = flow.rt.store
    facts = dict(
        verified=UPDATE["verified"],
        rdma_call_errors={
            "n": [
                dict(line=7, operation="ibv_modify_qp", error_code=110, interface="dev", port=1),
                dict(line=8, operation="ibv_modify_qp", error_code=110, interface="dev", port=1),
            ]
        },
    )
    for job in ("first", "other", "bad", "other_group", "again", "repeat"):
        devices = ["x"] if job == "other_group" else ["d"]
        run = s.record(
            "main", "attempt", job, {"jobs": {"n": {}}, "devices": devices, "purpose": "probe"}
        )
        ref = s.record(
            "observer",
            "settled",
            job,
            {"receipts": {"n": {"exit_code": int(job != "other")}}},
            sources=[run],
        )
        observation = s.lookup(ref)
        diagnosed = {ref: facts if job != "bad" else dict(facts, diagnostic_error="stale")}
        flow.deliver([observation], diagnosed, False)
        flow.deliver([observation], diagnosed, True)
        assert len(flow.tools.calls) == int(authorized and job in {"again", "repeat"})
    if authorized:
        [call] = flow.tools.calls
        c = call["constraints"]
        assert c["role"] == "experiment" and "submit" not in c
        assert {r for r in c["sources"] if not r.startswith("workflow/")} == {
            "attempt/first@1",
            "settled/first@1",
            "attempt/again@1",
            "settled/again@1",
        }
        assert not any(row["ref"].startswith("process/") for row in s.heads("main"))


def test_only_real_user_and_permitted_main_can_enable(flow):
    assert mandate(TEXT) == (120, TASK)
    for messages in (
        [dict(TEXT[0], _skill=True)],
        [dict(TEXT[0], _training_event=True)],
        [{"role": "user", "content": "ordinary"}] + TEXT,
        [{"role": "user", "content": "```\n" + TASK + "\n```"}],
        [{"role": "user", "content": TASK.replace("120", "0")}],
    ):
        assert not mandate(messages)
    flow.tools.disabled = {"spawn_worker"}
    assert Workflow.bind(flow.rt, flow.tools, TEXT) is None
    assert Workflow.bind(SimpleNamespace(actor="child"), flow.tools, TEXT) is None
    assert "reserved" in Research(flow.rt).execute("record", kind="workflow", id="test", data={})


def test_only_physical_signals_no_scoring():
    assert not signals({"diagnostic_error": "sha", **FAILURE}, True)
    assert not signals({"allocator_oom": {"node": [11]}, "verified": ["sha"]}, True)
    assert not signals(
        {
            "reported_progress": {"node": {"last_iteration_header": {"iteration": 1}}},
            "verified": ["sha"],
        },
        False,
    )
    assert [k for k, _ in signals(FAILURE, False)] == ["update"]
    assert [k for k, _ in signals(FAILURE, True)] == ["update", "capacity-with-update"]
    skipped = {
        **FAILURE,
        "reported_progress": {
            "node": {
                **UPDATE["reported_progress"]["node"],
                "last_update_event": {"iteration": 2, "updated": False},
            }
        },
    }
    assert [k for k, _ in signals(skipped, True)] == ["capacity-no-update-observed"]


def test_legacy_multiple_signals_bootstrap_one_researcher_and_replay(flow):
    row = observation(flow)
    batch = [row]
    diag = {row["ref"]: FAILURE}
    result = flow.deliver(batch, diag, False)
    calls = flow.tools.calls
    assert len(calls) == 1
    assert {i["status"] for i in result["investigations"]} == {"dispatched"}
    assert {c["constraints"]["role"] for c in calls} == {"researcher"}
    assert "exceptions" in flow.rt.store.lookup("workflow/research@1")["data"]["observation"]
    for c in calls:
        s = c["constraints"]
        assert "submit" not in s and s["sources"][0] == row["ref"]
        assert flow.rt.store.run_refs(s["investigation"], "job") == [
            "attempt/job@1",
            "settled/job@1",
        ]
        assert Path(c["output_ptr"]).parent == Path(s["writable"][0])
        assert c["inputs"] == [dict(kind="text", value=TASK)]
    assert flow.deliver([], {}, False) is None
    restored = Workflow.bind(flow.rt, flow.tools, TEXT)
    assert restored.deliver(batch, diag, True) == result
    assert len(calls) == 1
    assert json.loads(Research(flow.rt).execute("workflow")) == result
    assert not any(
        r["ref"].startswith(("candidate/", "baseline/", "point/"))
        for r in flow.rt.store.heads("main")
    )


def test_no_reuse_of_old_preflight_or_overlap_on_same_problem(flow):
    s = flow.rt.store
    target = "123abc"
    preflight = s.delegate(target, {"role": "researcher"}, "unrelated open investigation")
    assert preflight == target
    event = observation(flow)
    res = flow.investigate(investigation=target, goal="review", sources=[event["ref"]])
    assert res["status"] == "queued"
    assert not flow.tools.calls
    report = s.record(
        "runtime",
        "worker",
        target,
        dict(status="DONE", self_report="try a different design"),
        sources=["delegation/123abc@1"],
    )
    res = flow.deliver([s.lookup(report)], {}, False)
    assert len(flow.tools.calls) == 1
    assert res["unaddressed"][0]["ref"] == report
    s.record("main", "baseline", "A", {"data": "alternative is running"})
    assert flow.status()["unaddressed"]
    s.record(
        "main",
        "question",
        "independent",
        {"reason": "test later", "revisit": "next same-group run"},
        sources=[report],
    )
    s.record("main", "question", "independent", {"status": "revised"}, expected=1)
    assert flow.status()["unaddressed"] == []


def test_worker_claim_does_not_grant_authority(flow):
    fake = flow.rt.store.record(
        "runtime", "worker", "aaa", dict(status="REPORTED", self_report="auto-run job")
    )
    assert flow.deliver([flow.rt.store.lookup(fake)], {}, False)["unaddressed"]
    probe = observation(flow, purpose="probe")
    flow.deliver([probe], {probe["ref"]: FAILURE}, False)
    assert not flow.tools.calls
    assert not flow.status()["investigations"]


def test_no_silent_respawn_if_spawn_denied(flow):
    flow.tools.execute = lambda *args, **kw: "ERROR: slots full"
    row = observation(flow)
    result = flow.deliver([row], {row["ref"]: UPDATE}, False)
    assert result["investigations"][0]["status"] == "dispatch_error"
    assert flow.deliver([row], {row["ref"]: UPDATE}, True) == result


@pytest.mark.parametrize(
    "artifact",
    ["file", "missing", "symlink", "changed-check", "changed-sources", "race", "untyped"],
)
def test_live_native_contract_from_pasted_task(agent, tmp_path, monkeypatch, artifact):  # noqa: F811
    pasted.paste(agent, TASK)
    rt = agent._training
    assert rt.workflow is not None
    rt.ensure()
    rt.research_guard = None
    child = tmp_path / "child"
    child.write_text(
        f"#!{sys.executable}\n"
        + """import json,os
from pathlib import Path
folder=Path(os.environ["FLAGSCALE_OUTPUT_DIR"])
(folder/"role.json").write_text(json.dumps({k:v for k,v in os.environ.items() if k in ('FLAGSCALE_SKILL_ROLE','FLAGSCALE_TRAINING_SESSION','FLAGSCALE_TASK_ID')}))
"""
    )
    child.chmod(0o700)
    monkeypatch.setattr(workflow, "signal_summary", lambda *_: UPDATE)
    observation(rt.workflow, failed=False)
    batch = rt.deliver(agent.history)
    rt.acknowledge(batch)
    [record] = rt.workflow.status()["investigations"]
    assert record["status"] == "dispatched", record
    tid = record["delegation"].split("/")[1].split("@")[0]
    c = rt.ledger.get(tid).contract
    assert (
        c.constraints["skill_role"] == "training-rsi/researcher" and "submit" not in c.constraints
    )
    output = Path(c.output_ptr).with_name("role.json")
    for _ in range(200):
        if output.is_file() and output.stat().st_size:
            break
        time.sleep(0.05)
    values = json.loads(output.read_text())
    assert values["FLAGSCALE_TRAINING_SESSION"] == rt.session
    assert values["FLAGSCALE_TASK_ID"] == tid
    assert values["FLAGSCALE_SKILL_ROLE"] == "training-rsi/researcher"
    report = Path(c.output_ptr)
    if artifact in {"file", "race"}:
        report.write_text("technical observation")
    if artifact == "symlink":
        report.symlink_to(output)
    if artifact in {"changed-check", "changed-sources"}:
        contract = rt.ledger.task_dir(tid) / "contract.json"
        wire = json.loads(contract.read_text())
        if artifact == "changed-check":
            c.acceptance[0]["check"] = "touch should-not-run"
            wire["acceptance"] = c.acceptance
        else:
            wire["constraints"]["sources"] = []
        contract.write_text(json.dumps(wire))
    rt.ledger.write_result(
        tid,
        dict(
            output_ptr=str(report),
            summary="raw"
            if artifact == "untyped"
            else json.dumps(
                dict(
                    protocol="research/v1",
                    summary="check an alternate explanation",
                    handoff=dict(
                        hypothesis="uncertain",
                        uncertainty="sampling",
                        next_test="repeat",
                        evidence_refs=[],
                        outputs=[],
                    ),
                )
            ),
        ),
    )
    if artifact == "race":
        transition = rt.ledger.transition

        def adjudicated_first(key, new, **kwargs):
            transition(key, "TERMINATED", note="parent terminated during receipt check")
            return transition(key, new, **kwargs)

        monkeypatch.setattr(rt.ledger, "transition", adjudicated_first)
    rt.deliver(agent.history)
    expected = {
        "file": "DONE",
        "changed-check": "REPORTED",
        "changed-sources": "REPORTED",
        "race": "TERMINATED",
    }.get(artifact, "REJECTED")
    assert not (tmp_path / "should-not-run").exists()
    assert rt.ledger.get(tid).status == expected
    assert rt.workflow.status()["unaddressed"][0]["status"] == expected


def test_dispatched_report_response_is_durable_and_does_not_choose_the_route(flow):
    row = observation(flow)
    flow.deliver([row], {row["ref"]: UPDATE}, False)
    [ticket] = flow.status()["investigations"]
    key = ticket["delegation"].split("/")[1].split("@")[0]
    s = flow.rt.store
    report = dict(output="evidence", self_report="one alternative")
    ref = s.record(
        "runtime", "worker", key, dict(report, status="REPORTED"), sources=[ticket["delegation"]]
    )
    with pytest.raises(ValueError, match=ref):
        flow.check_completion()
    assert (
        json.loads(Research(flow.rt).execute("finish", outcome="paused", summary="manual pause"))[
            "outcome"
        ]
        == "paused"
    )
    s.record(
        "main", "evidence", "decision", {"reason": "rejected based on observation"}, sources=[ref]
    )
    s.record(
        "runtime",
        "worker",
        key,
        dict(report, status="DONE"),
        expected=1,
        sources=[ticket["delegation"]],
    )
    flow.check_completion()
    new = s.record(
        "runtime",
        "worker",
        key,
        dict(report, status="DONE", self_report="another proposal"),
        expected=2,
        sources=[ticket["delegation"]],
    )
    with pytest.raises(ValueError, match=new):
        flow.check_completion()


def test_new_reports_only_join_own_author_and_exact_contract_then_restore(flow):
    row = observation(flow)
    flow.deliver([row], {row["ref"]: FAILURE}, False)
    flow.investigate(goal="separate problem", investigation="second", sources=[row["ref"]])
    tickets = flow.status()["investigations"]
    s = flow.rt.store
    refs = []
    for ticket in tickets:
        contract = ticket["delegation"]
        key = contract.split("/")[1].partition("@")[0]
        proposal = s.record(key, "question", key, {"next_test": "look closer"}, sources=[contract])
        s.record("main", "question", "other-" + key, {"next_test": "unrelated"}, sources=[contract])
        report = s.record(
            "runtime",
            "worker",
            key,
            dict(status="REPORTED", self_report="report"),
            sources=[contract],
        )
        refs.append((proposal, report))
    first = flow.deliver([s.lookup(r) for _, r in refs], {}, False)
    cards = {x["receipt"]: x for x in first["new_reports"]}
    assert len(cards) == 2
    for proposal, report in refs:
        assert cards[report]["proposals"] == {proposal: "look closer"}
        assert cards[report]["source"] == row["ref"]
    proposal, report = refs[0]
    key = report.split("/")[1].partition("@")[0]
    contract = "delegation/" + key + "@1"
    done = s.record(
        "runtime",
        "worker",
        key,
        dict(status="DONE", self_report="report"),
        sources=[contract],
        expected=1,
    )
    assert "new_reports" not in flow.deliver([s.lookup(done)], {}, False)
    assert flow.status()["unaddressed"] and "new_reports" not in flow.status()
    s.record(
        "main",
        "evidence",
        "choice",
        dict(disposition="defer", reason="other study"),
        sources=[report],
    )
    restored = Workflow.bind(flow.rt, flow.tools, TEXT).deliver([], {}, True)
    assert [x["receipt"] for x in restored["new_reports"]] == [refs[1][1]]
    revision = s.record(
        "runtime",
        "worker",
        key,
        dict(status="DONE", self_report="revised"),
        sources=[contract],
        expected=2,
    )
    assert flow.deliver([s.lookup(revision)], {}, False)["new_reports"][0]["receipt"] == revision
    assert not s.history("attempt/other") and len(flow.tools.calls) == 2


def test_new_report_marker_and_duplicate_fields_only_in_model_view(flow):
    row = observation(flow)
    flow.deliver([row], {row["ref"]: UPDATE}, False)
    contract = flow.status()["investigations"][0]["delegation"]
    key = contract.split("/")[1].partition("@")[0]
    s = flow.rt.store
    report = s.record(
        "runtime",
        "worker",
        key,
        dict(status="DONE", self_report="untrusted claim"),
        sources=[contract],
    )
    history = [{"role": "system", "content": "root"}]
    batch = flow.rt.deliver(history)
    sent = flow.rt.request_context(history)
    assert "new_reports" in sent[0]["content"] and "untrusted claim" not in sent[0]["content"]
    assert "untrusted claim" in sent[-1]["content"] and report in sent[-1]["content"]
    flow.rt.acknowledge(batch)
    flow.rt.deliver(history)
    assert not flow.rt.report_turn and "new_reports" not in history[0]["content"]
    ref = "question/x@1"
    body = dict(
        workflow=flow.status(),
        research_context=dict(topics={ref: {"next_test": "full text"}}),
        decision_event=dict(
            decisions=[
                dict(ref=ref, next_test="full…", reason="r"),
                dict(ref="question/x@2", next_test="changed"),
            ]
        ),
    )
    assert not TrainingRuntime._focus_reports(body)
    assert body["decision_event"]["decisions"] == [
        {"ref": ref, "reason": "r"},
        {"ref": "question/x@2", "next_test": "changed"},
    ]
    assert body["workflow"]["unaddressed"] == [{"ref": report, "status": "DONE"}]
    assert flow.status()["unaddressed"][0]["summary"] == "untrusted claim"


def test_recovery_adopts_only_the_persisted_contract(flow):
    row = observation(flow)
    flow._observe([row], {row["ref"]: UPDATE})
    s = flow.rt.store
    ref = "workflow/research@1"
    s.record(
        "runtime",
        "workflow",
        "research",
        dict(s.lookup(ref)["data"], status="dispatching"),
        expected=1,
        sources=[ref],
    )
    assert flow.deliver([], {}, True)["investigations"][0]["status"] == "dispatching"
    s.delegate(
        "123456789123", dict(role="researcher", sources=[row["ref"], ref]), "same investigation"
    )
    result = flow.deliver([], {}, True)["investigations"][0]
    assert result["status"] == "dispatched" and result["delegation"] == "delegation/123456789123@1"
    assert not flow.tools.calls


def test_receipt_citation_action_and_return_are_distinct(flow):
    s = flow.rt.store
    s.delegate("child", dict(role="researcher"), "new approach")
    assignment = "delegation/child@1"
    point = s.record("child", "point", "idea", dict(title="other"), sources=[assignment])
    data = dict(output="result", self_report="alternative")
    report = s.record(
        "runtime", "worker", "child", dict(data, status="REPORTED"), sources=[assignment]
    )
    cite = s.record("main", "question", "q", dict(question="possible?"), sources=[point, report])
    done = s.record(
        "runtime", "worker", "child", dict(data, status="DONE"), expected=1, sources=[assignment]
    )
    s.record("main", "question", "q", dict(status="reopened"), expected=1)
    s.record("main", "candidate", "other", dict(conflicts=[point]), sources=[point])
    s.record("main", "attempt", "other", {}, sources=["question/q@2"])
    before = flow.status()
    assert not before["unaddressed"]
    assert before["cited_without_action_or_disposition"] == [point, done]
    assert all("actions" not in i for i in before["followthrough"])
    attempt = s.record("main", "attempt", "mine", {}, sources=[cite])
    assert all(
        i["actions"] == {attempt: {"via": cite, "receipts": []}}
        for i in flow.status()["followthrough"]
    )
    settled = s.record("observer", "settled", "mine", {}, sources=[attempt])
    after = flow.status()
    assert "cited_without_action_or_disposition" not in after
    assert all(i["actions"][attempt]["receipts"] == [settled] for i in after["followthrough"])
    assert not flow.tools.calls


def test_historical_action_kept_when_coordinator_revises_worker_question(flow):
    s = flow.rt.store
    s.delegate("child", dict(role="design"), "check")
    contract = "delegation/child@1"
    old = s.record("child", "question", "q", dict(next_test="replace this"), sources=[contract])
    point = s.record("main", "point", "p", {}, sources=[old])
    attempt = s.record("main", "attempt", "trial", {}, sources=[point])
    receipt = s.record("observer", "settled", "trial", {}, sources=[attempt])
    s.record(
        "runtime", "worker", "child", dict(status="DONE", self_report="see q"), sources=[contract]
    )
    head = s.record(
        "main", "question", "q", dict(status="answered-negative"), expected=1, sources=[receipt]
    )
    s.record("main", "attempt", "unrelated", {}, sources=[head])
    result = flow.status()
    assert "uncited_findings" not in result and "cited_without_action_or_disposition" not in result
    [prior] = [v for v in result["followthrough"] if v.get("historical_only")]
    assert prior == dict(
        ref=old,
        revised_by=head,
        historical_only=True,
        role="design",
        delegation=contract,
        actions={attempt: dict(via=point, receipts=[receipt])},
    )


def test_explicit_deferral_does_not_require_executing_the_suggestion(flow):
    s = flow.rt.store
    s.delegate("child", dict(role="attribution"), "evaluate")
    assignment = "delegation/child@1"
    item = s.record(
        "child", "evidence", "x", dict(next_test="check another observation"), sources=[assignment]
    )
    s.record(
        "runtime",
        "worker",
        "child",
        dict(status="DONE", self_report="scope limitation"),
        sources=[assignment],
    )
    assert flow.status()["uncited_findings"] == [item]
    response = s.record(
        "main",
        "question",
        "next",
        dict(disposition="defer", revisit="new topology"),
        sources=[item],
    )
    result = flow.status()
    assert "uncited_findings" not in result
    assert "cited_without_action_or_disposition" not in result
    entry = result["followthrough"][0]
    assert entry["response"] == dict(ref=response, disposition="defer", revisit="new topology")
    assert "actions" not in entry and not flow.tools.calls


def test_profile_does_not_reinvestigate_its_own_or_simulated_report(flow):
    s = flow.rt.store
    for role, counterfactual in (("attribution", False), ("main", True), ("main", False)):
        ref = s.record(
            "main",
            "profile",
            role + str(counterfactual),
            dict(role=role, counterfactual=counterfactual),
        )
        flow.deliver([s.lookup(ref)], {}, False)
    assert len(flow.tools.calls) == 1
    assert flow.tools.calls[0]["constraints"]["sources"][0] == ref


def test_skipped_latest_preserves_an_earlier_actual_update():
    from flagscale_agent.react.training.diagnostics import with_progress

    markers = {}
    valid = b'TRAINING_RSI {"kind":"update","iteration":3,"updated":true}\n'
    skipped = b'TRAINING_RSI {"kind":"update","iteration":4,"updated":false}\n'
    list(with_progress([valid, skipped], markers))
    assert markers["last_update_event"]["updated"] is False
    facts = {**UPDATE, "reported_progress": {"node": markers}}
    assert signals(facts, True)[0][1]["observed"] == [
        {"endpoint": "node", "iteration": 3, "line": 1}
    ]
    assert not signals({**facts, "verified": ["output_sha256"]}, True)
    conflict = {}
    list(with_progress([valid, skipped.replace(b"4", b"3")], conflict))
    assert not signals({**UPDATE, "reported_progress": {"node": conflict}}, True)


def test_native_capacity_queues_until_a_slot_returns_and_no_repeated_delta(flow, monkeypatch):
    from flagscale_agent.react.multi_agent import spawn

    row = observation(flow)
    monkeypatch.setattr(spawn, "MAX_CONCURRENT", 0)
    initial = flow.deliver([row], {row["ref"]: UPDATE}, False)
    assert initial["investigations"][0]["status"] == "queued"
    assert not flow.tools.calls
    assert flow.deliver([row], {row["ref"]: UPDATE}, False) is None
    monkeypatch.setattr(spawn, "MAX_CONCURRENT", 1)
    ready = flow.deliver([], {}, True)
    assert ready["investigations"][0]["status"] == "dispatched" and len(flow.tools.calls) == 1
    assert flow.deliver([row], {row["ref"]: UPDATE}, False) is None


def test_profile_completion_is_an_investigation_opportunity_not_an_accepted_graph(flow):
    for i, (failed, facts) in enumerate(((True, FAILURE), (False, {}), (False, UPDATE))):
        obs = observation(flow, "sample" + str(i), failed=failed, purpose="profile")
        flow.deliver([obs], {obs["ref"]: facts or {"diagnostic_error": "damaged"}}, False)
    assert len(flow.tools.calls) == 1
    [item] = flow.status()["investigations"]
    assert item["role"] == "researcher" and item["source"] == obs["ref"]
    assert not flow.rt.store.lookup(item["ref"])["data"]["observation"]["capture_verified"]
    assert not flow.rt.store.history("workflow/update")
    ref = flow.rt.store.record(
        "main", "profile", "graph", {"action": "summary", "role": "main"}, sources=[obs["ref"]]
    )
    flow.deliver([flow.rt.store.lookup(ref)], {}, False)
    assert len(flow.tools.calls) == 1


def test_timed_work_is_distinct_from_a_bare_iteration_label(flow):
    from flagscale_agent.react.training.diagnostics import with_progress

    row = observation(flow)
    header = (
        b"iteration 1/ 10 | consumed samples: 32 | elapsed time per iteration (ms): 123.4 | "
        b"global batch size: 32 | lm loss: 2.5 | grad norm: 1.02 | "
        b"number of skipped iterations: 0 | number of nan iterations: 0\n"
    )
    progress = {}
    list(with_progress([header], progress))
    assert progress["last_iteration_header"]["printed_interval"] == dict(
        step_ms=123.4, consumed=32, samples=32, loss=2.5, grad_norm=1.02, skips=0, nan=0
    )
    facts = {**FAILURE, "reported_progress": {"node": progress}}
    flow.deliver([row], {row["ref"]: facts}, False)
    assert len(flow.tools.calls) == 1
    for c in flow.tools.calls:
        note = c["inputs"][1]["value"]
        assert "123.4" in note and "区间均值" in note
        assert "123.4" not in c["goal"]
    progress = {}
    list(
        with_progress(
            [header.replace(b"skipped iterations: 0", b"skipped iterations: 1")], progress
        )
    )
    assert not signals({**UPDATE, "reported_progress": {"node": progress}}, False)


@pytest.mark.parametrize("value", [b"0", b"-1", b"nan", b"inf", b""])
def test_timing_header_without_elapsed_time_does_not_start_an_investigation(value):
    from flagscale_agent.react.training.diagnostics import with_progress

    template = (
        b"iteration 2/ 10 | elapsed time per iteration (ms): %s | "
        b"number of skipped iterations: 0 | number of nan iterations: 0\n"
    )
    invalid = template % value
    progress = {}
    list(with_progress([invalid], progress))
    facts = {**UPDATE, "reported_progress": {"node": progress}}
    assert not signals(facts, False)
    progress.clear()
    list(with_progress([(template % b"23.0").replace(b"2/", b"1/"), invalid], progress))
    assert signals(facts, False)[0][1]["observed"][0]["iteration"] == 1


def test_default_wait_wakes_on_other_group_without_assuming_completion(flow):
    from flagscale_agent.react.training.native import Experiment

    rt = flow.rt
    rt.store.record("main", "attempt", "active", {"endpoints": ["one"]})
    event = observation(flow, "other")
    args = dict(id="active", seconds=0.08)
    update = json.loads(Experiment(rt).execute("wait", **args))
    assert update["observation"] == "research_update" and event["ref"] in update["changed"]
    assert not rt.store.history("settled/active")
    assert event["ref"] in {r["ref"] for r in rt.pending()}
    explicit = json.loads(Experiment(rt).execute("wait", **args, until_settled=True))
    assert "observation" not in explicit and "settled" not in explicit
    assert not flow.tools.calls


def test_print_counts_rank_labels_and_capacity_are_distinct(flow):
    from flagscale_agent.react.training.diagnostics import allocation_scope

    scope = allocation_scope(
        {
            "left": {
                "exception_ranks": {"torch.OutOfMemoryError": [0, 1, 1], "ValueError": [2]},
                "cuda_oom": {"warning_lines": 4},
            },
            "right": {
                "exception_ranks": {"OutOfMemoryError": [1, 3]},
                "cuda_oom": {"traceback_lines": 5},
            },
            "unlabelled": {"cuda_oom": {"warning_lines": 3}},
        }
    )
    assert scope["distinct_exception_rank_labels"] == 3
    assert scope["by_endpoint"]["unlabelled"]["exception_rank_labels"] == []
    assert scope["by_endpoint"]["left"]["exception_rank_labels"] == [0, 1]
    obs = observation(flow)
    flow.deliver([obs], {obs["ref"]: {**FAILURE, "allocation_scope": scope}}, False)
    [researcher] = flow.tools.calls
    assert '"distinct_exception_rank_labels": 3' in researcher["inputs"][-1]["value"]
    assert "left" not in researcher["goal"]


def test_distinct_failed_calls_visible_on_citation_without_dispatch(flow):
    from flagscale_agent.react.training.diagnostics import allocation_scope

    obs = observation(flow)
    calls = [dict(rank=3, request_bytes="8", line=6), dict(rank=8, request_bytes="64", line=7)]
    scope = allocation_scope({"n": dict(cuda_allocation_call_errors=calls)})
    details = {"verified": UPDATE["verified"], "allocation_scope": scope}
    flow.deliver([obs], {obs["ref"]: details}, False)
    assert not flow.tools.calls
    tool = Research(flow.rt)
    saved = json.loads(
        tool.execute(
            "record", kind="evidence", id="claim", data={"summary": "inspect"}, sources=[obs["ref"]]
        )
    )
    factual = saved["cited_allocation_counts"][obs["ref"]]
    assert factual["cuda_allocation_call_errors"]["n"] == calls
    assert factual["distinct_exception_rank_labels"] == 0


def test_show_exact_counts_with_citation_but_do_not_change_claim(flow):
    from flagscale_agent.react.training.diagnostics import allocation_scope

    obs = observation(flow)
    info = allocation_scope({"worker": {"exception_ranks": {"OutOfMemoryError": [8, 10]}}})
    flow.deliver([obs], {obs["ref"]: {**FAILURE, "allocation_scope": info}}, False)
    tool = Research(flow.rt)
    claim = {"summary": "A revisable statement"}

    def record(key, refs):
        return json.loads(tool.execute("record", kind="evidence", id=key, sources=refs, data=claim))

    cited = record("cited", [obs["ref"]])
    assert cited["cited_allocation_counts"][obs["ref"]]["distinct_exception_rank_labels"] == 2
    assert flow.rt.store.lookup(cited["ref"])["data"] == claim
    assert "cited_allocation_counts" not in record("unrelated", [])
    flow.rt.store.record("observer", "settled", "job", obs["data"], expected=1)
    assert "cited_allocation_counts" not in record("old", [obs["ref"]])
