"""Check actual native contracts and delivery, not just the text of the guide."""

import hashlib
import json
from importlib import import_module
from io import BytesIO
from types import SimpleNamespace

import pytest

from . import test_workflow
from flagscale_agent.react.training import endpoints, focus, followthrough
from flagscale_agent.react.training.analysis_tools import Profile
from flagscale_agent.react.training.diagnostics import allocation_scope
from flagscale_agent.react.training.routing import EndpointSafety, ProcessScope
from flagscale_agent.react.training.runtime import TrainingRuntime
from flagscale_agent.react.training.store import SCRIPTS
from flagscale_agent.react.training.tools import Research
from flagscale_agent.react.training.workflow import signals

flow = test_workflow.flow


def prior(flow):
    s = flow.rt.store
    ref = s.record("main", "evidence", "step", dict(summary="real event"))
    s.delegate("first", dict(role="attribution", investigation="topic", sources=[ref]), "previous")
    data = dict(status="REPORTED", self_report="tentative finding", output="public.md")
    contribution = s.record(
        "first",
        "evidence",
        "observation",
        {"summary": "event"},
        issue="topic",
        sources=["delegation/first@1"],
    )
    worker = s.record("runtime", "worker", "first", data, sources=["delegation/first@1"])
    return ref, worker, contribution


def test_independent_handoff_is_bound_to_real_contract_and_resume(flow, monkeypatch, tmp_path):
    s = flow.rt.store
    ref, worker, contribution = prior(flow)
    s.record(
        "main", "evidence", "noise", dict(summary="unrelated prior investigation"), issue="topic"
    )
    s.record("first", "checkpoint", "first", dict(summary="private note"), issue="topic")
    s.record(
        "runtime",
        "worker",
        "first",
        dict(s.lookup(worker)["data"], status="DONE"),
        expected=1,
        sources=["delegation/first@1"],
    )
    args = dict(role="researcher", goal="distinguish mechanisms", after=worker)
    tool = Research(flow.rt)
    reply = json.loads(tool.execute("investigate", **args))
    assert reply["status"] == "dispatched"
    assert json.loads(tool.execute("investigate", **args)) == reply
    [spec] = flow.tools.calls
    c = spec["constraints"]
    assert worker in c["sources"] and c["focused"] and "submit" not in c
    actor = reply["delegation"].split("/")[1].split("@")[0]
    findings = followthrough.project(s.pending("main", "main", all_versions=True))
    assert any(reply["delegation"] in r.get("actions", {}) for r in findings)
    monkeypatch.setenv("FLAGSCALE_TASK_ID", actor)
    monkeypatch.setenv("FLAGSCALE_TRAINING_SESSION", flow.rt.session)
    ledger = SimpleNamespace(get=lambda _: SimpleNamespace(contract=SimpleNamespace(constraints=c)))
    rt = TrainingRuntime(tmp_path / "child", ledger)
    history = []

    def receive():
        batch = rt.deliver(history)
        rt.acknowledge(batch)
        assert history[-1]["role"] == "user"
        return history[-1]["content"]

    text = receive()
    assert worker in text and "tentative finding" in text and contribution in text
    assert "unrelated prior investigation" not in text and "private note" not in text
    assert not s.delivery("evidence/noise@1", "topic")["topic"]
    assert actor in s.delivery("evidence/noise@1", "topic", processed=True)["topic"]
    assert not rt.deliver(history) and len(history) == 1
    rt.recover = True
    assert "tentative finding" in receive()
    s.record("main", "evidence", "step", dict(summary="new observation"), expected=1)
    text = receive()
    assert "revised_inputs" in text and ref in text and "evidence/step@2" in text
    assert "tentative finding" not in text
    assert "ERROR" in Research(rt).execute("investigate", **args)


def test_selective_delivery_does_not_collapse_distinct_questions(flow):
    ref, worker, _ = prior(flow)
    first = flow.investigate(role="researcher", goal="question one", sources=[ref])
    other = flow.investigate(role="researcher", goal="question two", sources=[ref])
    assert first["delegation"] != other["delegation"] and first["output"] != other["output"]
    assert worker not in first["sources"]
    with pytest.raises(ValueError):
        flow.investigate(role="experiment", goal="untrusted", sources=["checkpoint/x@1"])
    flow.rt.store.record(
        "runtime",
        "worker",
        "first",
        dict(status="REJECTED"),
        expected=1,
        sources=["delegation/first@1"],
    )
    with pytest.raises(ValueError):
        focus.request(flow.rt.store, role="researcher", goal="invalid", after=worker)
    assert len(flow.tools.calls) == 2


def test_bound_endpoint_plan_checked_again_after_guard(tmp_path):
    plan = tmp_path / "jobs.json"
    plan.write_text(json.dumps({"id": "test", "jobs": {"rank": {"argv": ["echo", "ok"]}}}))
    args = dict(
        action="submit",
        job_file="jobs.json",
        job_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),
    )
    assert endpoints.submission(tmp_path, args)["id"] == "test"
    guard = EndpointSafety([ProcessScope()], root=tmp_path)
    from flagscale_agent.react.guard import GuardContext

    ctx = GuardContext(tool_name="experiment", tool_args=args)
    assert not guard.check_all_pre(ctx)
    with pytest.raises(ValueError):
        endpoints.submission(tmp_path, dict(args, id="other"))
    plan.write_text(json.dumps({"jobs": {"rank": {"argv": ["cat", "/proc/1/environ"]}}}))
    with pytest.raises(ValueError, match="digest"):
        endpoints.submission(tmp_path, args)
    assert guard.check_all_pre(ctx)
    args.update(job_sha256=hashlib.sha256(plan.read_bytes()).hexdigest())
    assert guard.check_all_pre(ctx)
    (tmp_path / "link").symlink_to(plan)
    with pytest.raises(ValueError):
        endpoints.submission(tmp_path, dict(args, job_file="link"))


@pytest.mark.parametrize(
    "devices,order_only",
    [
        (["gpu-b", "gpu-a"], True),
        (["gpu-b", "gpu-c"], False),
        (["gpu-b", "gpu-b"], False),
        (["gpu-a", ["gpu-b"]], False),
        ("gpu-a", False),
    ],
)
def test_endpoint_conflicts_explain_order_without_echoing_values(tmp_path, devices, order_only):
    spec = dict(
        jobs={"n0": {"argv": ["private-command"]}}, devices=["gpu-a", "gpu-b"], owner="mine"
    )
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(spec))
    args = dict(action="submit", job_file=plan.name, job_sha256=endpoints.fingerprint(plan))
    with pytest.raises(ValueError) as error:
        endpoints.submission(tmp_path, dict(args, owner="other", jobs={}, devices=devices))
    message = str(error.value)
    assert "fields: devices, jobs, owner." in message
    assert ("different order" in message) == order_only
    assert not any(s in message for s in ("gpu-", "private-command", "mine", "other"))
    assert endpoints.submission(tmp_path, args)["devices"] == spec["devices"]
    assert endpoints.submission(tmp_path, dict(args, **spec))["devices"] == spec["devices"]


def test_public_versions_follow_a_cross_topic_report_not_the_mailbox(flow, tmp_path, monkeypatch):
    s = flow.rt.store
    original, report, output = prior(flow)
    s.record(
        "first",
        "evidence",
        "too-late",
        dict(summary="later"),
        issue="topic",
        sources=["delegation/first@1"],
    )
    s.record(
        "first",
        "checkpoint",
        "first",
        dict(summary="private"),
        issue="topic",
        sources=["delegation/first@1"],
    )
    result = flow.investigate(role="researcher", goal="check", after=report, investigation="other")
    tid = result["delegation"].split("/")[1].split("@")[0]
    monkeypatch.setenv("FLAGSCALE_TASK_ID", tid)
    monkeypatch.setenv("FLAGSCALE_TRAINING_SESSION", flow.rt.session)
    c = flow.tools.calls[0]["constraints"]
    ledger = SimpleNamespace(get=lambda _: SimpleNamespace(contract=SimpleNamespace(constraints=c)))
    rt = TrainingRuntime(tmp_path / "child", ledger)
    assert rt.issue == "other"
    history = []
    rt.acknowledge(rt.deliver(history))
    first = json.loads(history[0]["content"].split("\n", 1)[1])["handoffs"][0]
    assert first["contributions"] == [output] and first["sources"] == [original]
    query = first["read_only_query"].copy()
    assert query.pop("tool") == "research"
    result = json.loads(Research(rt).execute(**query))
    assert result["records"] == {output: {"summary": "event"}}
    assert result["unverified_summary"] == "tentative finding"
    assert "private" not in str(result) and "too-late" not in str(result)
    s.record(
        "first", "evidence", "observation", dict(summary="correction"), expected=1, issue="topic"
    )
    assert not rt.pending()
    rt.acknowledge(rt.deliver(history))
    assert "evidence/observation@2" in history[-1]["content"]
    assert "tentative finding" not in history[-1]["content"]
    revised = json.loads(Research(rt).execute(**query))
    assert revised["revised_inputs"][output] == "evidence/observation@2"
    assert "unverified_summary" not in revised and "records" not in revised
    rt.deliver(history)
    assert len(history) == 2
    error = Research(flow.rt).execute(
        "investigate", role="researcher", goal="wrong API", constraints={}
    )
    assert "spawn_worker" in error and "focused" in error and len(flow.tools.calls) == 1


def test_manual_report_distinguishes_prior_trial_from_followthrough(flow):
    s = flow.rt.store
    raw, first, output = prior(flow)
    s.delegate("joint", dict(role="researcher", investigation="fresh", sources=[first]), "test")
    q = s.record("main", "question", "why", {"next_test": "event"}, sources=[first])
    trial = s.record("main", "attempt", "independent", {}, sources=[q])
    s.record("main", "attempt", "unrelated", {}, sources=[raw])
    data = dict(status="REPORTED", self_report="independent design", output="plan.md")
    ref = s.record("runtime", "worker", "joint", data, sources=["delegation/joint@1"])
    s.record("main", "attempt", "after", {}, sources=[q])
    s.record("main", "question", "why", {"next_test": "new test"}, expected=1, sources=[raw])
    done = s.record(
        "runtime",
        "worker",
        "joint",
        dict(data, status="DONE"),
        expected=1,
        sources=["delegation/joint@1"],
    )
    view = flow.deliver([s.lookup(ref), s.lookup(done)], {}, False)
    [card] = view["new_reports"]
    assert card["receipt"] == done and card["submitted_before_report"] == [trial]
    assert card["sources"] == [first]
    assert not flow.status().get("investigations")
    assert not s.history("workflow/joint")


def test_no_superseded_report_summary_in_detailed_status(flow):
    s = flow.rt.store
    raw, report, _ = prior(flow)
    assert flow.status()["unaddressed"][0]["summary"] == "tentative finding"
    revised = s.record("main", "evidence", "step", {"summary": "updated event"}, expected=1)
    [item] = flow.status()["unaddressed"]
    assert item["ref"] == report and "summary" not in item
    assert item["revised_inputs"] == {raw: revised}


def test_collective_handoff_keeps_late_member_without_repeating_trace(flow, tmp_path, monkeypatch):
    page = tmp_path / "page.json"

    def analyze(rows):
        page.write_text(
            json.dumps(dict(graph_id="abc", run="foo", step=0, rows=rows, returned=len(rows)))
        )
        return Profile(flow.rt).call(
            "collective", dict(input="page.json", ranks=[2, 4, 7], sources=[])
        )

    base = dict(op="allreduce", comm_group="1", seq="0", duration_ns=4)
    rows = [
        dict(base, idx=i, rank=rank, start_ns=t, detail={"opaque": "huge raw payload"})
        for i, (rank, t) in enumerate(((2, 12), (4, 3750), (7, 20)))
    ]
    obs = analyze(rows)
    assert obs["raw_start_span_ns"] == 3738 and obs["last"]["rank"] == 4
    assert obs["clock_alignment"] == "unverified"
    assert obs["input_sha256"] == hashlib.sha256(page.read_bytes()).hexdigest()
    ref = obs["ref"]
    flow.deliver([flow.rt.store.lookup(ref)], {}, False)
    assert not flow.tools.calls
    reply = flow.investigate(role="researcher", goal="check", sources=[ref])
    tid = reply["delegation"].split("/")[1].split("@")[0]
    monkeypatch.setenv("FLAGSCALE_TASK_ID", tid)
    monkeypatch.setenv("FLAGSCALE_TRAINING_SESSION", flow.rt.session)
    c = flow.tools.calls[0]["constraints"]
    ledger = SimpleNamespace(get=lambda _: SimpleNamespace(contract=SimpleNamespace(constraints=c)))
    rt = TrainingRuntime(tmp_path / "child", ledger)
    history = []
    rt.deliver(history)
    content = history[0]["content"]
    assert "huge raw payload" not in content
    record = json.loads(content.split("\n", 1)[1])["records"][ref]
    assert record["last_rank"] == 4 and record["raw_start_span_ns"] == 3738
    for group in (rows[::2], rows + rows[:1], rows + [dict(rows[0], rank=0)]):
        assert "raw_start_span_ns" not in analyze(group)
    with pytest.raises(ValueError, match="one comm_group"):
        analyze([*rows[:2], dict(rows[2], seq="1")])


def test_focus_preserves_numerical_scope_and_separates_forecast():
    measured = focus._details(
        "measurement/job@1",
        dict(
            attempt="job",
            window=[4, 6],
            value=123,
            metric="step",
            unit="ms",
            workload_complete=True,
            settings={"reference": "measurement/ref@1"},
            evidence={"initial_identity": {"scope": "partial"}},
        ),
    )
    assert measured["value"] == 123 and measured["reference"] == "measurement/ref@1"
    assert "仅诊断" in measured["numerical_use"] and "predicted" not in measured
    pred = focus._details(
        "prediction/proposal@1",
        {"metrics": {"mean_step_ms": 100, "peak_bytes": {"allocated": {"gpu": 1024}}}},
    )
    assert pred["predicted"] == {"mean_step_ms": 100} and pred["peak_bytes_in_record"]
    assert "gpu" not in str(pred) and "value" not in pred
    terminal = focus._details("settled/job@1", {"receipts": {"endpoint": {"exit_code": 12}}})
    assert terminal == {"endpoint_exit_codes": {"endpoint": 12}}


def test_oom_handoff_separates_source_location_from_another_endpoints_header():
    stream = BytesIO(
        b'[rank6]: File "/private/run/cross_entropy.py", line 28, in calculate_logits_max\n'
        b"[rank6]: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 7.58 GiB.\n"
        b'[rank5]: File "/private/run/else.py", line 55, in unrelated\n'
        b"[rank5]: RuntimeError: launch failed\n"
    )
    parsed = import_module(SCRIPTS + "measurement.failure_evidence").scan(stream, details=False)
    header = dict(iteration=1, line=274, skipped=False, printed_interval={"step_ms": 264448})
    facts = {
        "exception_sites": {"n0": parsed["exception_sites"]},
        "reported_progress": {"n1": {"last_iteration_header": header}},
    }
    summary = focus._oom_brief(facts, "a6")
    assert summary["exception_sites"] == {
        "n0": [dict(file="cross_entropy.py", source_line=28, function="calculate_logits_max")]
    }
    assert summary["last_printed_headers"] == {"n1": dict(iteration=1, line=274, skipped=False)}
    assert "private" not in str(summary) and "7.58" not in str(summary)
    assert summary["read_only_query"] == dict(
        tool="experiment", action="diagnose", id="a6", view="summary"
    )
    assert not focus._oom_brief({"cuda_oom": {"n0": {"warning_lines": 2}}}, "a6")


def test_triton_runtime_oom_hands_off_the_exact_failed_prediction(flow):
    stream = BytesIO(
        b'[rank2]:   File "driver.py", line 331, in __call__\n'
        b'[rank7]:   File "driver.py", line 331, in __call__\n'
        b"[rank2]: RuntimeError: Triton Error [CUDA]: out of memory\n"
        b"[rank7]: RuntimeError: launch failed\n"
        b"[rank8]: warning: Triton Error [CUDA]: out of memory\n"
    )
    parsed = import_module(SCRIPTS + "measurement.failure_evidence").scan(stream, details=False)
    assert parsed["exception_ranks"] == {"RuntimeError": [2, 7]}
    scope = allocation_scope({"node": parsed})
    assert scope["by_endpoint"]["node"]["exception_rank_labels"] == [2]
    facts = dict(
        verified=test_workflow.UPDATE["verified"],
        exception_sites={"node": parsed["exception_sites"]},
        allocation_scope=scope,
    )
    assert not signals(facts, False) and not signals(dict(facts, verified=[]), True)
    assert not signals(dict(facts, exception_sites={"node": parsed["exception_sites"][1:]}), True)
    s = flow.rt.store
    change = s.record("main", "candidate", "nocp", {"changes": "test"})
    pred = s.record("main", "prediction", "forecast", {"metrics": {"mean_step_ms": 123}})
    other = s.record("main", "prediction", "unrelated", {"metrics": {"mean_step_ms": 321}})
    job = s.record("main", "attempt", "test", {"jobs": {"node": {}}}, sources=[change, pred])
    settled = s.record(
        "observer", "settled", "test", {"receipts": {"node": {"exit_code": 1}}}, sources=[job]
    )
    flow.deliver([s.lookup(settled)], {settled: facts}, False)
    [spec] = flow.tools.calls
    c = spec["constraints"]
    assert c["role"] == "researcher" and c["focused"] and "submit" not in c
    assert {settled, job, pred, change} <= set(c["sources"])
    assert other not in c["sources"]


def test_wait_timeout_preserves_inflight_job(flow, monkeypatch):
    from flagscale_agent.react.training.native import Experiment

    flow.rt.store.record("main", "attempt", "active", {"endpoints": ["one"]})
    waiter = Experiment(flow.rt)
    monkeypatch.setattr(
        "flagscale_agent.react.training.native.time.sleep",
        lambda *_: pytest.fail("zero-second wait slept"),
    )
    assert "settled" not in json.loads(waiter.execute("wait", id="active", timeout=0))
    for kwargs in ({"timeout": 0, "seconds": 0}, {"timeout": -1}, {"seconds": "0"}):
        assert waiter.execute("wait", id="active", **kwargs).startswith("ERROR")
    assert not flow.rt.store.history("settled/active")


def test_explicit_handoff_checks_sources_added_during_investigation(flow):
    s = flow.rt.store
    raw = s.record("main", "evidence", "log", dict(summary="raw"))
    more = s.record("main", "evidence", "further", dict(summary="first value"))
    contract = "delegation/author@1"
    s.delegate("author", dict(role="researcher", investigation="other", sources=[raw]), "test")
    forecast = {"summary": "counterexample", "next_test": ["probe", "read stream"]}
    out = s.record(
        "author", "evidence", "finding", forecast, issue="other", sources=[contract, more]
    )
    body = "report " * 80 + "important qualification"
    report = s.record(
        "runtime",
        "worker",
        "author",
        dict(status="REPORTED", self_report=body, output="report.md"),
        sources=[contract],
    )
    card = focus.card(s, report)
    assert card["summary_truncated"] and "important qualification" not in str(card)
    tool = Research(flow.rt)
    full = json.loads(tool.execute("handoff", after=report))
    assert full["unverified_summary"] == body and full["records"] == {out: forecast}
    assert "summary_truncated" not in full
    assert tool.execute("handoff", after=report, investigation="other").startswith("ERROR:")
    s.delegate("unrelated", dict(role="attribution", investigation="other", sources=[raw]), "other")
    with pytest.raises(ValueError, match="delegation"):
        focus.read_report(s, report, "unrelated")
    fixed = s.record("main", "evidence", "further", dict(summary="new value"), expected=1)
    new = json.loads(tool.execute("handoff", after=report))
    assert new["revised_inputs"] == {more: fixed} and "records" not in new
    assert "counterexample" not in str(new)


def test_collective_event_selects_declared_members_and_does_not_infer_from_count(flow, tmp_path):
    page = tmp_path / "mixed.json"

    def run(rows, **extra):
        page.write_text(
            json.dumps(dict(graph_id="g", run="s", step=3, rows=rows, returned=len(rows)))
        )
        return Profile(flow.rt).call("collective", dict(input="mixed.json", event="r1:4", **extra))

    def row(rank, seq, group):
        return dict(
            id=f"r{rank}:{seq}",
            rank=rank,
            idx=rank * 10 + seq,
            op="allreduce",
            comm_group=str(group),
            seq=seq,
            start_ns=rank * 10,
            duration_ns=50 - rank * 9,
            detail=dict(comms=dict(members=[1, 2], group=group, seq=str(seq), op="allreduce")),
        )

    one = row(1, 4, 9)
    page1 = [one, row(2, 4, 1), row(2, 5, 9)]
    partial = run(page1)
    assert partial["ranks"] == [1, 2] and partial["missing"] == [2]
    assert partial["excluded_rows"] == 2 and partial["member_declarations"] == 1
    assert partial["query"]["filters"] == dict(comm_group="9", seq=4, op="allreduce", limit=3)
    assert "raw_start_span_ns" not in partial and "raw_end_span_ns" not in partial
    full = run([*page1, row(2, 4, 9)])
    assert full["raw_start_span_ns"] == 10 and full["raw_end_span_ns"] == 1
    assert full["clock_alignment"] == "unverified"
    with pytest.raises(ValueError, match="conflicting"):
        run(page1, ranks=[1])
    with pytest.raises(ValueError, match="unique event"):
        run([one, one])
    with pytest.raises(ValueError, match="unique event"):
        run(page1[1:])
    with pytest.raises(ValueError, match="supply ranks"):
        run([dict(one, detail={})])
    with pytest.raises(ValueError, match="disagree"):
        run([dict(one, detail=dict(comms=dict(seq="3", members=[1, 2])))])
    with pytest.raises(ValueError, match="conflicting"):
        run([one, dict(row(2, 4, 9), detail=dict(comms=dict(members=[2, 3])))])


def test_investigation_artifact_destinations(tmp_path, monkeypatch):
    from flagscale_agent.react.training.routing import _contract_write

    monkeypatch.chdir(tmp_path)
    own = tmp_path / "out"
    own.mkdir()
    other = tmp_path / "shared"
    other.mkdir()
    (own / "link").symlink_to(other, target_is_directory=True)
    constraints = dict(writable=[str(own)])
    worker = SimpleNamespace(contract=SimpleNamespace(constraints=constraints))
    rt = SimpleNamespace(
        actor="worker", focused=True, ledger=SimpleNamespace(get=lambda actor: worker)
    )

    def check(cmd):
        return _contract_write(rt, "shell", {"command": cmd})

    assert check("mkdir -p patches && cp out/patch.py patches/patch.py")
    assert check("cp out/patch.py shared/patch.py")
    assert check("cd out; cp patch.py ../shared/patch.py")
    assert check("cd out; cp patch.py link/patch.py")
    assert check("echo ok > shared/output")
    assert _contract_write(rt, "write_file", dict(path=str(other / "test.py")))
    assert _contract_write(rt, "edit_file", dict(path=str(own / "link/test.py")))
    assert check("cd out && cp ../shared/ref.py work.py && mkdir -p tmp") is None
    assert check('cd out && echo "foo > ../x" > "my test" 2>/dev/null') is None
    assert check("python - <<'PY'\nprint('cp a outside')\nPY") is None
    assert check("cat ../shared/info.txt | head -1") is None
    assert _contract_write(rt, "write_file", dict(path=str(own / "test.py"))) is None
    rt.actor = "main"
    assert check("cp out/patch.py shared/patch.py") is None


def test_handoff_keeps_prediction_ranges_separate_from_observations():
    metrics = dict(
        mean_step_ms=dict(lower=8, upper=10),
        peak_bytes={
            "allocated": {"d1": dict(lower=15, upper=19), "d2": 32},
            "incomplete": {"d1": 5, "d2": None},
            "reserved": {"lower": 15, "upper": 32},
        },
    )
    response = focus._details("prediction/c@1", dict(metrics=metrics))
    assert response["predicted"] == dict(mean_step_ms=dict(lower=8, upper=10))
    assert response["predicted_peak_envelope_bytes"] == {
        "allocated": dict(devices=2, min_lower=15, max_upper=32)
    }
    assert "d1" not in str(response) and "d2" not in str(response)
    assert "observed_peak_envelope_bytes" not in response
    observed = focus._details(
        "measurement/t@1",
        dict(
            attempt="t",
            window=[1, 2],
            value=9,
            metric="step",
            unit="ms",
            evidence={"peak_bytes": {"allocated": {"d1": 18, "d2": 21}}},
        ),
    )
    assert observed["observed_peak_envelope_bytes"] == {
        "allocated": dict(devices=2, min_lower=18, max_upper=21)
    }
    assert "predicted" not in str(observed)


@pytest.mark.parametrize("linked", [True, False])
def test_researcher_advancing_own_question_is_not_an_external_correction(flow, linked):
    s = flow.rt.store
    first = s.record("main", "question", "exposure", {"judgment": "old"})
    s.delegate(
        "reader", dict(role="attribution", investigation="probe", sources=[first]), "recheck"
    )
    job = "delegation/reader@1"
    evidence = s.record(
        "reader",
        "evidence",
        "time",
        {"summary": "warning preceded capture"},
        issue="probe",
        sources=[job, first],
    )
    second = s.record(
        "reader",
        "question",
        "exposure",
        {"judgment": "not supported"},
        expected=1,
        issue="probe",
        sources=[job, first] + ([evidence] if linked else []),
    )
    receipt = s.record(
        "runtime",
        "worker",
        "reader",
        dict(status="DONE", self_report="verified revision"),
        sources=[job],
    )
    result = focus.read_report(s, receipt, "main")
    if linked:
        assert result["revisions_in_report"] == {first: second}
        assert result["records"][second]["judgment"] == "not supported"
        assert first not in result["records"] and "revised_inputs" not in result
        assert result["unverified_summary"] == "verified revision"
    else:
        assert result["revised_inputs"] == {first: second}
        assert "records" not in result
    third = s.record(
        "main",
        "question",
        "exposure",
        {"judgment": "new observation"},
        expected=2,
        sources=[second],
    )
    late = focus.read_report(s, receipt, "main")
    assert late["revised_inputs"][second] == third
    assert not {"unverified_summary", "records"}.intersection(late)
