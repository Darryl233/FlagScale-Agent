"""As-of projections for questions, commitments and observable actions."""

import json

from .test_runtime import rt as rt
from flagscale_agent.react.training.store import objects, records
from flagscale_agent.react.training.tools import Research


def test_decision_is_not_an_assignment_and_review_is_not_feedback(rt):
    s = rt.store
    raw = s.record("main", "evidence", "trace", {"summary": "one rank"})
    result = Research(rt).execute(
        action="question",
        id="delay",
        data={
            "question": "Which dependency?",
            "disposition": "defer until the trace arrives",
            "commitment": "compare the last consumer",
            "revisit": "trace captured",
        },
        sources=[raw],
    )
    q = json.loads(result)["ref"]
    before = s.decision_context("main")
    assert before["decisions"] == [
        {
            "ref": q,
            "question": "Which dependency?",
            "disposition": "defer until the trace arrives",
            "commitment": "compare the last consumer",
            "revisit": "trace captured",
            "investigation": "delay",
            "sources": [raw],
        }
    ]
    heads = s.heads("main")
    assert objects.stated_questions(heads)[q]["commitment"] == "compare the last consumer"
    assert objects.research_context(heads)["topics"][q]["disposition"].startswith("defer")
    assert objects.board(heads)["question"][0]["commitment"] == "compare the last consumer"

    # Neither an audit, same investigation, same source, nor a proposal is an action.
    review = s.record("main", "decision_review", "guard", {"judgment": "advice"}, sources=[q])
    s.record("main", "evidence", "note", {}, sources=[review])
    s.record("main", "candidate", "idea", {}, sources=[q])
    s.delegate("other", dict(role="attribution", investigation="delay", sources=[raw]), "same")
    assert s.decision_context("main") == before
    assert review not in objects.stated_questions(s.heads("main"))[q]["used_by"]
    assert objects.decision_context([]) == {"decisions": []}


def test_late_worker_report_stays_bound_to_original_decision_and_reader(rt):
    s = rt.store
    first = s.record("main", "question", "x", {"commitment": "attribute"}, issue="x")
    s.delegate("a", dict(role="attribution", investigation="x", sources=[first]), "inspect")
    d = "delegation/a@1"
    s.record("runtime", "worker", "a", {"status": "RUNNING"}, sources=[d])
    s.record("main", "question", "y", {"question": "private to y"}, issue="y")
    later = s.record(
        "main", "question", "x", {"disposition": "adjust"}, expected=1, issue="x", sources=[first]
    )
    proof = s.record("a", "evidence", "result", {"file": "hidden"}, sources=[d], issue="x")
    report = s.record(
        "runtime",
        "worker",
        "a",
        {"status": "DONE", "self_report": "own claim"},
        sources=[d],
        expected=1,
    )
    s.record("a", "checkpoint", "a", {"summary": "private"}, sources=[proof])
    state = s.decision_context("x", actor="a")
    assert "private" not in json.dumps(state)
    assert "own claim" not in json.dumps(state)
    (entry,) = state["decisions"]
    assert entry["ref"] == later and "actions" not in entry
    (old,) = entry["prior"]
    assert old == dict(
        ref=first,
        commitment="attribute",
        actions=[d],
        receipts=[report],
        receipt_status={report: "DONE"},
        evidence=[proof],
        uncited_feedback=[proof, report],
    )
    s.record("main", "question", "x", {"reason": "follow up"}, expected=2, sources=[proof])
    assert s.decision_context("x")["decisions"][0]["prior"][-1]["uncited_feedback"] == [report]
    assert s.decision_context("x", actor="a")["decisions"][0]["prior"][-1] == old


def test_indirect_submission_and_remeasurement_preserve_exact_bindings(rt):
    s = rt.store
    q = s.record("main", "question", "x", {"next_test": "candidate"})
    other = s.record("main", "question", "other", {})
    control = s.record("main", "measurement", "control", {}, sources=[other])
    candidate = s.record("main", "candidate", "c", {}, sources=[q])
    forecast = s.record("main", "prediction", "cost", {}, sources=[candidate])
    attempt = s.record("main", "attempt", "a", {"status": "intent"}, sources=[forecast])
    s.record("main", "candidate", "c", {"parent": candidate}, expected=1, sources=[candidate])
    assert s.decision_context("main")["decisions"][0] == {
        "ref": q,
        "next_test": "candidate",
        "actions": [attempt],
    }
    terminal = s.record(
        "observer", "settled", "a", {"receipts": {"node": {"exit_code": 0}}}, sources=[attempt]
    )
    old = s.record("main", "measurement", "m", {}, sources=[attempt, terminal, control])
    update = s.record("main", "question", "x", {"judgment": "extend"}, sources=[old], expected=1)
    new = s.record("main", "measurement", "m", {}, expected=1, sources=[attempt, terminal, control])
    records_at_cut = records.read(s.path, s.task, history=True)["records"]
    context = objects.decision_context(reversed(records_at_cut))
    assert context == s.decision_context("main")
    row, independent = context["decisions"]
    assert row["ref"] == update
    assert row["revised_inputs"] == {old: new}
    assert row["prior"][0]["receipt_status"] == {terminal: {"node": 0}}
    assert row["prior"][0]["uncited_feedback"] == [new]
    assert row["prior"][0]["evidence"] == [new]
    assert independent["evidence"] == [control] and "actions" not in independent
    previous = objects.decision_context(records_at_cut[:-1])["decisions"][0]
    assert "revised_inputs" not in previous
    assert "uncited_feedback" not in previous["prior"][0]
    assert previous["prior"][0]["evidence"] == [old]


def test_mutual_links_and_multiple_question_versions_do_not_leak_or_loop(rt):
    s = rt.store
    q1 = s.record("main", "question", "first", {"commitment": "original"})
    q2 = s.record("main", "question", "first", {"commitment": "revise"}, expected=1)
    records.append(
        s.path,
        s.task,
        [
            dict(kind="point", id="p", links={"uses": [q1, "candidate/c@1"]}, data={}),
            dict(kind="candidate", id="c", links={"input": ["point/p@1"]}, data={}),
            dict(kind="attempt", id="a", links={"input": ["candidate/c@1", q2]}, data={}),
        ],
        author="main",
        write_id="mutual",
    )
    (row,) = s.decision_context("main")["decisions"]
    assert row["ref"] == q2 and row["prior"][0]["ref"] == q1
    assert row["actions"] == row["prior"][0]["actions"] == ["attempt/a@1"]


def test_replacement_evidence_without_a_link_is_a_correction_not_a_new_reply(rt):
    s = rt.store
    q = s.record("main", "question", "x", {"commitment": "trace"})
    old = s.record("main", "evidence", "obs", {}, sources=[q])
    new = s.record("main", "evidence", "obs", {"summary": "unrelated run"}, expected=1)
    (item,) = s.decision_context("main")["decisions"]
    assert item["revised_feedback"] == {old: new}
    assert not item.get("uncited_feedback") and not item.get("evidence")


def test_unassigned_worker_report_is_visible_without_inventing_an_assignment(rt):
    s = rt.store
    raw = s.record("main", "evidence", "raw", {})
    q = s.record("main", "question", "x", {"question": "Why?"}, issue="x", sources=[raw])
    s.delegate("w", dict(role="researcher", investigation="x", sources=[raw]), "inspect")
    contract = "delegation/w@1"
    s.record("runtime", "worker", "w", {"status": "RUNNING"}, sources=[contract])
    assert "unlinked_worker_feedback" not in s.decision_context("main")
    result = s.record(
        "runtime",
        "worker",
        "w",
        {"status": "DONE", "self_report": "not verified"},
        sources=[contract],
        expected=1,
    )
    state = json.loads(Research(rt).execute(action="decisions"))
    assert state["unlinked_worker_feedback"] == {result: {"delegation": contract, "status": "DONE"}}
    assert "not verified" not in json.dumps(state)
    assert "actions" not in state["decisions"][0]
    assert "unlinked_worker_feedback" not in s.decision_context("unrelated")

    # Explicit uptake is local to the reader. It cannot backdate an assignment.
    s.record("main", "question", "x", {"judgment": "open"}, expected=1, sources=[q, result])
    updated = s.decision_context("main")
    assert "unlinked_worker_feedback" not in updated
    assert "actions" not in updated["decisions"][0]
    assert (
        s.decision_context("x", actor="w")["unlinked_worker_feedback"]
        == state["unlinked_worker_feedback"]
    )


def test_worker_identity_alone_does_not_prove_receipt_of_a_contract(rt):
    s = rt.store
    q = s.record("main", "question", "x", {"question": "Which rank?"}, issue="x")
    for name in ("a", "b"):
        s.delegate(name, dict(role="researcher", investigation="x", sources=[q]), "inspect")
    # An inconsistent receipt must not be attached to either contract.
    report = s.record(
        "runtime",
        "worker",
        "a",
        {"status": "DONE", "self_report": "uncertain"},
        sources=["delegation/b@1"],
        issue="x",
    )
    state = s.decision_context("main")
    assert "receipts" not in state["decisions"][0]
    assert state["unlinked_worker_feedback"][report]["delegation"] is None
    assert rt.handoff("x")["contracts"]["delegation/a@1"]["worker"] is None
    assert "role" not in objects.board(s.heads("main"))["worker"][0]
    note = s.record("main", "question", "note", {"question": "Scope?"}, sources=[report])
    assert (
        "worker_sources" not in objects.linked_questions(s.heads("main"), note)["questions"][note]
    )


def test_cost_history_separates_automatic_computation_citation_and_binding():
    rows = []

    def add(ref, sources=(), **data):
        rows.append(
            dict(
                ref=ref,
                data=data,
                author="main",
                revision=len(rows) + 1,
                inputs={"input": list(sources)},
            )
        )
        return ref

    m = add("measurement/ref@1", evidence=dict(gtp_bounds=dict(mean_rows=100)))
    add("measurement/bad@1", evidence=dict(gtp_bounds=dict(unavailable="no inputs")))
    assert objects.decision_context(rows)["cost_history"]["recorded"] == {}
    b = add(
        "point/conditions@1",
        [m],
        cost_study=dict(action="bounds", observed=m, result=dict(layout={})),
    )
    c = add(
        "evidence/screen@1",
        [m, b],
        cost_study=dict(action="cost", observed=m, result=dict(rows={})),
    )
    plan = add("candidate/first@1", [b, c])
    alt = add("candidate/second@1", [c], conflicts=[c])
    add("attempt/unbound@1", [plan])
    add("attempt/rejected@1", [alt], candidate=alt)
    forecast = add("prediction/first@1", [c, plan], candidate=plan)
    run = add("attempt/run@1", [plan, forecast], candidate=plan, prediction=forecast)
    correction = add("measurement/ref@2", [m])
    newer = add(
        "evidence/screen@2",
        [correction],
        cost_study=dict(action="cost", observed=correction, result={}),
    )
    history = objects.decision_context(reversed(rows))["cost_history"]
    assert history["automatic"] == [m]
    records = history["recorded"]
    assert records[b]["cited_by"] == [c, plan]
    assert records[c]["submission_bindings"] == {plan: [run], forecast: [run]}
    assert records[c]["observed_replaced_by"] == correction
    assert records[c]["replaced_by"] == newer
    assert "submission_bindings" not in records[newer]
    partial = objects.decision_context([r for r in rows if r["ref"] in {c, plan}])["cost_history"]
    assert partial["recorded"][c]["cited_by"] == [plan]
    assert "observed" not in partial["recorded"][c]
    assert "submission_bindings" not in partial["recorded"][c]


def test_cost_basis_and_outcome_are_distinct_exact_visible_links():
    rows = []

    def add(ref, *sources, **data):
        rows.append(
            dict(ref=ref, revision=len(rows) + 1, data=data, links={"input": list(sources)})
        )
        return ref

    a = add("attempt/broken@1")
    bad = add("settled/broken@1", a, receipts={"n": {"exit_code": 1}})
    spec = dict(action="cost", result={"printed_basis": {"attempt": a, "settled": bad}})
    plan = add("candidate/fix@1", a, bad, cost_study=spec)
    run = add("attempt/retry@1", plan, candidate=plan)
    pending = add("attempt/wait@1", plan, candidate=plan)
    add("attempt/cites@1", plan)
    add("settled/other@1", run)
    end = add("settled/retry@1", run, receipts={"n": {"exit_code": 0}})
    m = add("measurement/retry@1", run, end, attempt="retry", window=[2, 4])
    latest = add("measurement/retry@2", run, end, m, attempt="retry", window=[4, 6])
    add("measurement/other@1", run, end, attempt="other")
    add("measurement/partial@1", end, attempt="retry")
    add("measurement/missing@1", run, attempt="retry")
    assert objects.decision_context(rows[:3])["cost_history"]["recorded"][plan][
        "printed_basis"
    ] == {
        "attempt": a,
        "settled": bad,
        "exit_codes": {"n": 1},
    }
    history = objects.decision_context(reversed(rows))["cost_history"]
    assert history["bound_receipts"] == {
        run: {
            end: {
                "exit_codes": {"n": 0},
                "measurements": {
                    m: {"window": [2, 4], "replaced_by": latest},
                    latest: {"window": [4, 6]},
                },
            }
        },
        pending: {},
    }
    restricted = objects.decision_context([r for r in rows if r["ref"] not in {bad, end}])
    assert "printed_basis" not in restricted["cost_history"]["recorded"][plan]
    assert restricted["cost_history"]["bound_receipts"] == {run: {}, pending: {}}
