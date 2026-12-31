"""Review public handoffs together at a new observation, without making research decisions."""

from .test_research_guard import deliver, observer as observer
from .test_review_correlation import measure, submit
from .test_runtime import rt as rt
from flagscale_agent.react.training.research_guard import ResearchGuard


def returned(rt, name, text, *sources, status="DONE", role="researcher"):
    contract = rt.store.record("main", "delegation", name, {"role": role}, sources=sources)
    return rt.store.record(
        "runtime", "worker", name, {"status": status, "self_report": text}, sources=[contract]
    )


def test_latest_worker_status_is_not_inherited_by_a_renewed_delegation(rt, observer):
    returned(rt, "x", "precheck", status="REPORTED")
    returned(rt, "y", "checking", status="RUNNING", role="experiment")
    returned(rt, "z", "returned")
    rt.store.record("main", "delegation", "z", {"role": "researcher"}, expected=1)
    measure(rt, submit(rt, "a", "ab"))
    observer.last_error = "invalid"
    observer.side_effect = None
    observer.return_value = None
    view = deliver(rt)["decision_event"]
    states = {"researcher": {"REPORTED": 1, "NO_RECEIPT": 1}, "experiment": {"RUNNING": 1}}
    assert view["outstanding"]["delegation_status"] == states
    assert observer.call_args.args[0]["decisions"]["delegation_status"] == states
    assert "独立复核未完成" in view["review"]["scope"]


def test_two_handoffs_reviewed_once_at_next_observation_with_untrusted_tails(rt, observer):
    original = rt.store.record("main", "question", "setup", {"question": "Where is the gap?"})
    base = measure(rt, submit(rt, "base", "ab"))
    deliver(rt)
    current = rt.store.record("main", "question", "setup", {"status": "investigating"}, expected=1)
    running = submit(rt, "inflight", "ba")  # Already running when the workers reported.
    experiment = returned(rt, "trial", "Setup", original, base, role="experiment")
    assert deliver(rt)["decision_event"]["events"] == ["worker_feedback"]
    text = "Summary " + "x" * 10000 + " Next observation? Unresolved wait."
    worker = returned(rt, "attrib", text, original, base)
    assert deliver(rt)["decision_event"]["events"] == ["worker_feedback"]
    observer.assert_called_once()
    rt.research_guard = ResearchGuard(rt, observer, lambda: "Reopened")
    for i in range(15):
        rt.store.record("main", "evidence", f"later-{i}", {})
    trial = measure(rt, running)
    event = deliver(rt)["decision_event"]
    assert event["events"] == ["worker_followup"]
    assert "Unresolved wait." not in str(event)
    assert observer.call_count == 2
    packet = observer.call_args.args[0]
    assert packet["decisions"]["worker_followups"] == {trial: [experiment, worker]}
    evidence = packet["evidence"]
    assert {experiment, worker, current, base, trial, "delegation/attrib@1"} <= evidence.keys()
    assert original not in evidence
    receipt = evidence[worker]["observed"]
    assert receipt["self_report"].startswith("Summary")
    assert receipt["self_report"].endswith("Unresolved wait.")
    assert receipt["unverified_self_report"] and len(receipt["self_report"]) <= 2000
    audit = rt.store.lookup(event["review"]["ref"])["data"]
    assert audit["worker_followups"] == {trial: [experiment, worker]} and text not in str(audit)
    rt.research_guard = ResearchGuard(rt, observer, lambda: "Reopened again")
    measure(rt, submit(rt, "more", "ab"))
    assert "decision_event" not in deliver(rt)
    assert observer.call_count == 2


def test_unrelated_group_topic_and_rewindow_do_not_spend_pending_handoff(rt, observer):
    q = rt.store.record("main", "question", "timing", {})
    other = rt.store.record("main", "question", "other", {})
    attempt = submit(rt, "base", "ab")
    base = measure(rt, attempt)
    deliver(rt)
    worker = returned(rt, "real", "Needs data", q, base)
    returned(rt, "env", "Setup", q)
    returned(rt, "stillbusy", "No result", q, base, status="RUNNING")
    deliver(rt)
    rt.store.record("main", "measurement", "rewindow", {"attempt": "base"}, sources=[attempt])
    measure(rt, submit(rt, "other-group", "xy", q), base)
    measure(rt, submit(rt, "other-topic", "ab", other))
    deliver(rt)
    observer.assert_called_once()
    first = measure(rt, submit(rt, "right", "ab", q))
    measure(rt, submit(rt, "again", "ab", q))
    deliver(rt)
    assert observer.call_args.args[0]["decisions"]["worker_followups"] == {first: [worker]}
    assert observer.call_count == 2


def test_same_report_transition_retry_and_overlapping_review_do_not_duplicate(rt, observer):
    base = measure(rt, submit(rt, "one", "ab"))
    review = deliver(rt)["decision_event"]["review"]["ref"]
    rt.research_guard.respond(review, "Inspect.")
    worker = returned(rt, "w", "Check", base, status="REPORTED")
    deliver(rt)
    trial = measure(rt, submit(rt, "next", "ab"))
    event = deliver(rt)["decision_event"]
    assert "post_review_measurement" in event["events"]
    assert observer.call_count == 2
    assert observer.call_args.args[0]["decisions"]["worker_followups"] == {trial: [worker]}
    rt.store.record(
        "runtime",
        "worker",
        "w",
        {"status": "DONE", "self_report": "Check"},
        sources=["delegation/w@1"],
        expected=1,
    )
    deliver(rt)
    measure(rt, submit(rt, "same", "ab"))
    deliver(rt)
    assert observer.call_count == 2
    corrected = rt.store.record(
        "runtime",
        "worker",
        "w",
        {"status": "DONE", "self_report": "New evidence"},
        sources=["delegation/w@1"],
        expected=2,
    )
    deliver(rt)
    new = measure(rt, submit(rt, "revision", "ab"))
    deliver(rt)
    assert observer.call_args.args[0]["decisions"]["worker_followups"] == {new: [corrected]}
    assert observer.call_count == 3


def test_coalesced_versions_keep_first_arrival_and_latest_citable_receipt(rt, observer):
    base = measure(rt, submit(rt, "base", "ab"))
    deliver(rt)
    early = submit(rt, "early", "ab")
    measure(rt, early)
    returned(rt, "w", "Public result", base, status="REPORTED")
    measure(rt, early, expected=1)  # Older observation revised after the report.
    fresh = submit(rt, "fresh", "ab")
    measure(rt, fresh)
    current = measure(rt, fresh, expected=1)
    done = rt.store.record(
        "runtime",
        "worker",
        "w",
        {"status": "DONE", "self_report": "Public result"},
        sources=["delegation/w@1"],
        expected=1,
    )
    deliver(rt)
    assert observer.call_count == 2
    assert observer.call_args.args[0]["decisions"]["worker_followups"] == {current: [done]}


def test_revised_anchor_and_forged_receipt_are_not_carried_forward(rt, observer):
    attempt = submit(rt, "base", "ab")
    base = measure(rt, attempt)
    deliver(rt)
    returned(rt, "old", "Stale", base)
    revised = measure(rt, attempt, expected=1)
    contract = rt.store.record(
        "main", "delegation", "fake", {"role": "researcher"}, sources=[revised]
    )
    rt.store.record(
        "some-worker",
        "worker",
        "fake",
        {"status": "DONE", "self_report": "Unverified"},
        sources=[contract],
    )
    deliver(rt)
    measure(rt, submit(rt, "later", "ab"))
    deliver(rt)
    observer.assert_called_once()


def test_many_untrusted_reports_share_one_presentation_budget(rt, observer):
    base = measure(rt, submit(rt, "base", "ab"))
    deliver(rt)
    names = [f"worker-{i}" for i in range(8)]
    reports = [returned(rt, name, "Start " + "x" * 4000 + " End", base) for name in names]
    trial = measure(rt, submit(rt, "next", "ab"))
    deliver(rt)
    assert observer.call_count == 2
    packet = observer.call_args.args[0]
    assert packet["decisions"]["worker_followups"] == {trial: reports}
    excerpts = [packet["evidence"][name]["observed"]["self_report"] for name in reports]
    assert all(text.startswith("Start") and text.endswith("End") for text in excerpts)
    assert sum(map(len, excerpts)) <= 4096
