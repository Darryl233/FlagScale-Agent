"""Offline replay of replies to an earlier question after a coordinator revision."""

from .test_research_guard import deliver, measure, observer as observer
from .test_runtime import rt as rt
from flagscale_agent.react.training.research_guard import _brief


def test_late_receipts_survive_delivery_and_review_under_the_assigned_version(rt, observer):
    s = rt.store
    first = s.record("main", "question", "q", {"commitment": "trace"}, issue="q")
    current = s.record("main", "question", "q", {"judgment": "testing"}, expected=1)
    reports = []
    for role in ("experiment", "researcher"):
        s.delegate(role, dict(role=role, investigation="q", sources=[first]), "inspect")
        contract = "delegation/" + role + "@1"
        s.record("runtime", "worker", role, {"status": "RUNNING"}, sources=[contract])
        deliver(rt)
        if role == "researcher":
            proof = s.record(role, "evidence", "trace", {}, sources=[current, contract])
        reports.append(
            s.record(
                "runtime",
                "worker",
                role,
                {"status": "DONE", "self_report": "worker text"},
                sources=[contract],
                expected=1,
            )
        )
        event = deliver(rt)["decision_event"]
        (brief,) = event["decisions"]
        assert brief["ref"] == current and brief["earlier"] == [first]
        assert brief["prior_uncited_receipts"] == {first: reports}
        assert "unlinked_worker_feedback" not in event and "worker text" not in str(brief)
    assert brief["uncited_feedback"] == [proof]
    observer.assert_not_called()
    measure(rt, "run")
    follow_up = deliver(rt)["decision_event"]
    packet = observer.call_args.args[0]
    assert follow_up["decisions"] == packet["decisions"]["questions"] == [brief]

    s.record("main", "question", "q", {"judgment": "defer"}, expected=2, sources=[reports[1]])
    (question,) = s.decision_context("main")["decisions"]
    assert _brief(question)["prior_uncited_receipts"] == {first: reports[:1]}
    s.record("main", "question", "q", {"judgment": "continue"}, expected=3, sources=reports[:1])
    (question,) = s.decision_context("main")["decisions"]
    assert "prior_uncited_receipts" not in _brief(question)


def test_revised_evidence_does_not_become_a_receipt(rt):
    s = rt.store
    q = s.record("main", "question", "q", {"commitment": "check"})
    old = s.record("main", "evidence", "obs", {}, sources=[q])
    s.record("main", "question", "q", {}, expected=1)
    new = s.record("main", "evidence", "obs", {}, expected=1)
    (question,) = s.decision_context("main")["decisions"]
    brief = _brief(question)
    assert brief["earlier"] == [q]
    assert brief["prior_revised_feedback"] == {q: {old: new}}
    assert "prior_uncited_receipts" not in brief


def test_new_receipt_revision_does_not_inherit_a_citation(rt):
    s = rt.store
    first = s.record("main", "question", "q", {}, issue="q")
    s.delegate("w", dict(role="researcher", investigation="q", sources=[first]), "inspect")
    contract = "delegation/w@1"
    data = {"status": "DONE", "self_report": "initial"}
    old = s.record("runtime", "worker", "w", data, sources=[contract])
    second = s.record("main", "question", "q", {}, expected=1, sources=[old])
    attempt = s.record("main", "attempt", "trial", {}, sources=[second])
    s.record("main", "question", "q", {}, expected=2)
    updated = s.record(
        "runtime", "worker", "w", dict(data, self_report="updated"), expected=1, sources=[contract]
    )
    settled = s.record("observer", "settled", "trial", {}, sources=[attempt])
    (question,) = s.decision_context("main")["decisions"]
    assert _brief(question)["prior_uncited_receipts"] == {first: [updated], second: [settled]}
