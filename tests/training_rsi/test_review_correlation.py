"""A parallel completion must not consume another investigation's review opportunity."""

from .test_research_guard import call, deliver, observer as observer
from .test_runtime import rt as rt
from flagscale_agent.react.training.research_guard import ResearchGuard


def submit(rt, name, group, *sources):
    return rt.store.record("main", "attempt", name, {"devices": list(group)}, sources=sources)


def measure(rt, attempt, *extra, expected=0, author="main"):
    name = attempt.partition("/")[2].partition("@")[0]
    return rt.store.record(
        author,
        "measurement",
        name,
        {"attempt": name, "window": [2, 4]},
        sources=[attempt, *extra],
        expected=expected,
    )


def answer(rt):
    review = deliver(rt)["decision_event"]["review"]["ref"]
    return rt.research_guard.respond(review, "Inspect the next evidence.")


def test_other_group_in_flight_does_not_spend_review_even_with_numerical_control(rt, observer):
    q = rt.store.record("main", "question", "setup", {"question": "Which consumer?"})
    peer = submit(rt, "already-running", "xy", q)
    base = measure(rt, submit(rt, "base", "ab", q))
    reply = answer(rt)
    other = measure(rt, peer, base, author="worker1")
    unrelated = deliver(rt)["decision_event"]
    assert unrelated["events"] == ["measurement_group"] and unrelated["focus"] == [other]
    observer.assert_called_once()
    rt.research_guard = ResearchGuard(rt, observer, lambda: "Resume.")
    trial = measure(rt, submit(rt, "next", "ba", q), author="worker2")
    follow = deliver(rt)["decision_event"]
    assert follow["focus"] == [trial] and follow["after_response"] == reply
    assert follow["events"] == ["post_review_measurement"]
    assert observer.call_count == 2
    measure(rt, submit(rt, "repeat", "ab", q))
    assert "decision_event" not in deliver(rt)


def test_coalesced_measurement_uses_the_visible_revision_once(rt, observer):
    measure(rt, submit(rt, "base", "ab"))
    reply = answer(rt)
    attempt = submit(rt, "next", "ab")
    old = measure(rt, attempt)
    new = measure(rt, attempt, expected=1)
    follow = deliver(rt)["decision_event"]
    assert follow["after_response"] == reply and follow["focus"] == [new]
    assert old not in observer.call_args.args[0]["evidence"]
    measure(rt, attempt, expected=2)
    assert "post_review_measurement" not in deliver(rt)["decision_event"]["events"]
    assert observer.call_count == 2


def test_direct_submission_source_can_cross_groups_without_assuming_equivalence(rt, observer):
    base = measure(rt, submit(rt, "base", "ab"))
    reply = answer(rt)
    alternate = measure(rt, submit(rt, "cross", "xy", base))
    follow = deliver(rt)["decision_event"]
    assert follow["after_response"] == reply and follow["focus"] == [alternate]
    assert observer.call_count == 2


def test_different_questions_on_same_devices_do_not_consume_each_other(rt, observer):
    q = rt.store.record("main", "question", "q", {})
    q2 = rt.store.record("main", "question", "elsewhere", {})
    measure(rt, submit(rt, "base", "ab", q))
    reply = answer(rt)
    measure(rt, submit(rt, "unrelated", "ab", q2))
    assert "decision_event" not in deliver(rt)
    measure(rt, submit(rt, "new", "ab", q))
    assert deliver(rt)["decision_event"]["after_response"] == reply


def test_distinct_pending_reviews_coalesce_without_losing_either_worker(rt, observer):
    originals = [
        measure(rt, submit(rt, name, group)) for name, group in (("one", "ab"), ("two", "xy"))
    ]
    deliver(rt)
    replies = []
    for i, ref in enumerate(originals):
        raw = rt.store.record(
            "runtime",
            "decision_review",
            f"case{i}",
            dict(event="first_measurement", challenge=dict(refs=[ref], question="What changed?")),
        )
        replies.append(rt.research_guard.respond(raw, "Observe."))
    # Move both original measurements outside the normal recent evidence excerpt.
    for i in range(15):
        rt.store.record("main", "evidence", f"later-{i}", {})
    done = [
        measure(rt, submit(rt, name, group), author=name)
        for name, group in (("second", "xy"), ("first", "ab"))
    ]
    event = deliver(rt)["decision_event"]
    assert event["focus"] == done
    assert event["after_responses"] == {done[0]: [replies[1]], done[1]: [replies[0]]}
    packet = observer.call_args.args[0]
    for i, reply in enumerate(replies):
        assert reply not in packet["evidence"]
        assert originals[i] in packet["evidence"]
        link = packet["decisions"]["followups"][reply]
        assert link["observed"] == done[1 - i] and link["challenged_refs"] == [originals[i]]
    audit = rt.store.lookup(event["review"]["ref"])["data"]
    assert audit["after_responses"] == event["after_responses"]
    assert observer.call_count == 2
    measure(rt, submit(rt, "repeat1", "ab"))
    measure(rt, submit(rt, "repeat2", "xy"))
    assert "decision_event" not in deliver(rt)


def record_reply(rt, name, ref):
    return rt.store.record(
        "runtime",
        "decision_review",
        name,
        dict(
            event="first_measurement",
            challenge=dict(refs=[ref], question="Which evidence?"),
            response="Inspect.",
        ),
    )


def test_exact_submission_link_preserves_other_review_on_same_devices(rt, observer):
    originals = [measure(rt, submit(rt, name, "ab")) for name in ("one", "two")]
    deliver(rt)
    replies = [record_reply(rt, f"case{i}", ref) for i, ref in enumerate(originals)]
    measure(rt, submit(rt, "ambiguous", "ab"))
    assert "decision_event" not in deliver(rt)
    for i, original in enumerate(originals):
        trial = measure(rt, submit(rt, f"trial{i}", "ab", original))
        assert deliver(rt)["decision_event"]["after_responses"] == {trial: [replies[i]]}


def test_bound_revision_distinguishes_late_result_from_new_action(rt, observer):
    q = call(rt, "question", id="q", data={"question": "Which action?"})["ref"]
    base = measure(rt, submit(rt, "base", "ab", q))
    review = deliver(rt)["decision_event"]["review"]["ref"]
    running = submit(rt, "pre", "ab", base)
    revised = call(
        rt,
        "question",
        id="q",
        data={"judgment": "Limited coverage."},
        expected=1,
        sources=[base],
        review_ref=review,
        review_response="Inspect.",
    )["ref"]
    reply = rt.store.history(review)[-1]["ref"]
    measure(rt, running)
    assert "decision_event" not in deliver(rt)
    trial = measure(rt, submit(rt, "fresh", "ab", revised))
    assert deliver(rt)["decision_event"]["after_responses"] == {trial: [reply]}
    assert observer.call_args.args[0]["decisions"]["followups"][reply]["response_record"] == revised


def test_other_group_after_reply_temporal_and_numerical_links_are_not_enough(rt, observer):
    q = rt.store.record("main", "question", "q", {})
    original = measure(rt, submit(rt, "base", "ab", q))
    reply = answer(rt)
    measure(rt, submit(rt, "different-group", "xy", q), original)
    assert deliver(rt)["decision_event"]["events"] == ["measurement_group"]
    measure(rt, submit(rt, "same-group", "ab", q))
    assert deliver(rt)["decision_event"]["after_response"] == reply
