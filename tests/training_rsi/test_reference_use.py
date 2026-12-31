"""A numerical reference can remain provisional across later measurements."""

from .test_research_guard import deliver, observer as observer
from .test_review_correlation import measure, submit
from .test_runtime import rt as rt
from flagscale_agent.react.training.research_guard import ResearchGuard


def test_review_can_distinguish_comparison_order_from_requested_groups(rt, observer):
    a = measure(rt, submit(rt, "a", "xy"))
    b = measure(rt, submit(rt, "b", "xy"))
    fields = dict(
        groups=[[[b, "B"], [a, "A"]]],
        selected_submission_order=[a, b],
        groups_in_submission_order=False,
        printed_only=[a],
        step_reduction_percent=2.0,
    )
    pair = rt.store.record("main", "comparison", "order", fields, sources=[a, b])
    for n in range(15):
        rt.store.record("main", "evidence", str(n), {"summary": "extra"})
    data = rt.research_guard.packet(rt.store.heads("main"), "finish", focus=[pair])["evidence"]
    assert data[pair]["observed"] == fields
    assert {a, b} <= data.keys()


def reviewed(rt, original):
    b = rt.store.record(
        "main", "baseline", "b", {"reference": original, "status": "interim"}, sources=[original]
    )
    response = rt.store.record(
        "runtime",
        "decision_review",
        "reviewed",
        {
            "event": "baseline",
            "response_record": b,
            "response": "Defer freeze",
            "challenge": {"refs": [original]},
        },
    )
    return b, response


def compare(rt, attempt, control, *, expected=0, linked=True):
    name = attempt.split("/")[1].split("@")[0]
    return rt.store.record(
        "main",
        "measurement",
        name,
        {"attempt": name, "settings": {"reference": control}},
        sources=[attempt, control] if linked else [attempt],
        expected=expected,
    )


def test_control_status_follows_first_observation_even_if_submitted_earlier(rt, observer):
    base = measure(rt, submit(rt, "base", "ab"))
    trial = submit(rt, "early", "ab")
    deliver(rt)
    b, reply = reviewed(rt, base)
    deliver(rt)
    old = compare(rt, trial, base)
    current = compare(rt, trial, base, expected=1)
    ev = deliver(rt)["decision_event"]
    assert "reference_use" in ev["events"] and old not in ev["focus"]
    assert "after_responses" not in ev
    packet = observer.call_args.args[0]
    assert ev["reference_uses"] == packet["decisions"]["reference_uses"]
    assert set((base, b, current)) <= packet["evidence"].keys()
    assert ev["reference_uses"][current] == [
        dict(
            baseline=b,
            reference=base,
            review=reply,
            response="Defer freeze",
            status="interim",
            submitted_before_reply=True,
        )
    ]
    rt.research_guard = ResearchGuard(rt, observer, lambda: "resumed")
    compare(rt, submit(rt, "late", "ab"), base)
    assert "decision_event" not in deliver(rt)
    assert observer.call_count == 2


def test_unlinked_or_superseded_baseline_not_used(rt, observer):
    base = measure(rt, submit(rt, "base", "ab"))
    deliver(rt)
    reviewed(rt, base)
    compare(rt, submit(rt, "unlinked", "ab"), base, linked=False)
    assert "decision_event" not in deliver(rt)
    rt.store.record(
        "main",
        "baseline",
        "b",
        {"reference": base, "status": "different"},
        sources=[base],
        expected=1,
    )
    compare(rt, submit(rt, "latest", "ab"), base)
    assert "decision_event" not in deliver(rt)
    observer.assert_called_once()


def test_only_control_link_not_same_group_or_numerical_coincidence(rt, observer):
    base = measure(rt, submit(rt, "base", "ab"))
    other = measure(rt, submit(rt, "other", "ab"))
    deliver(rt)
    reviewed(rt, base)
    compare(rt, submit(rt, "irrelevant", "ab"), other)
    assert "decision_event" not in deliver(rt)
    trial = compare(rt, submit(rt, "first", "xy"), base)
    event = deliver(rt)["decision_event"]
    assert not event["reference_uses"][trial][0]["submitted_before_reply"]
    assert "measurement_group" in event["events"]
    assert observer.call_count == 2
