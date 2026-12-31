"""Read-only projections of exact intent versions. No experiment names infer bindings."""

from .test_native import LEASE, call as call, launch, log
from .test_runtime import rt as rt


def candidate(call, **extra):
    return call(
        "research", "candidate", id="B", data={"title": "Trial", "changes": ["delta"]}, **extra
    )


def forecast(call, ref, **extra):
    return call(
        "research",
        "record",
        kind="prediction",
        id="cost",
        data={"candidate": ref, "window": [2, 2], "metrics": {"mean_step_ms": 7}},
        **extra,
    )


def test_late_registration_does_not_retrofit_an_existing_submission(call, rt):
    # Same relative order as the late registration. No timing or name heuristic.
    early = launch(call, "AB-B10", log())
    assert early["candidate"] is None and early["bound_predictions"] == []
    initial = rt.store.lookup(early["attempt"])
    c = candidate(call)
    p = forecast(call, c["ref"])
    assert c["submit_fields"] == {"candidate": c["ref"]}
    assert p["submit_fields"] == {"candidate": c["ref"], "prediction": p["ref"]}
    for record in (c, p):
        facts = record["submission_bindings"]
        assert facts["earlier_visible_count"] == 1 and facts["attempts"] == []
        assert "AB-B10" not in str(facts)
        assert "submission_bindings" not in rt.store.lookup(record["ref"])["data"]
    assert rt.store.lookup(early["attempt"]) == initial
    future = launch(call, "other-id", log(), **p["submit_fields"])
    for record in (c, p):
        facts = call("research", "get", ref=record["ref"])["submission_bindings"]
        (row,) = facts["attempts"]
        assert row["matches_submit_fields"] is True and row["attempt"] == future["attempt"]
        assert row["candidate"] == future["candidate"] == c["ref"]
        assert row["bound_predictions"] == future["bound_predictions"] == [p["ref"]]
        assert row["submitted_revision"] > facts["registered_revision"]
    call("experiment", "release", **LEASE)


def test_prediction_only_evidence_and_revisions_do_not_change_original_binding(call, rt):
    c = candidate(call)["ref"]
    original = forecast(call, c)
    p = original["ref"]
    # Candidate input alone is supporting evidence. Forecast inputs bind at submission.
    source_only = rt.store.record("main", "attempt", "source-only", {}, sources=[c, p])
    typed = rt.store.record("main", "attempt", "typed", dict(candidate=c), sources=[c, p])
    revised = forecast(call, c, expected=1)
    (previous,) = revised["submission_bindings"]["attempts"]
    assert previous["attempt"] == typed and previous["bound_predictions"] == [p]
    assert previous["candidate"] == c and not previous["matches_submit_fields"]
    older = call("research", "read", ref=p)["submission_bindings"]["attempts"]
    assert [a["attempt"] for a in older] == [source_only, typed]
    assert [a["matches_submit_fields"] for a in older] == [False, True]
    assert older[0]["candidate"] is None
    different = candidate(call, expected=1)
    assert different["submission_bindings"]["attempts"] == []
    assert call("research", "get", ref=c)["submission_bindings"]["attempts"] == older


def test_reverse_citation_is_not_a_submission_binding(call, rt):
    explicit = rt.store.record("main", "attempt", "explicit", {})
    rt.store.record("main", "attempt", "B", {})
    c = candidate(call, sources=[explicit])
    (prior,) = c["submission_bindings"]["attempts"]
    assert prior["attempt"] == explicit and prior["matches_submit_fields"] is False
    assert prior["candidate"] is None and prior["bound_predictions"] == []
    assert prior["submitted_revision"] < c["submission_bindings"]["registered_revision"]


def test_worker_get_only_projects_subscribed_intents(call, rt, monkeypatch):
    import json
    from types import SimpleNamespace

    from flagscale_agent.react.training.runtime import TrainingRuntime
    from flagscale_agent.react.training.tools import Research

    c = candidate(call)["ref"]
    first, hidden = [
        rt.store.record("main", "attempt", name, dict(candidate=c), sources=[c])
        for name in ("first", "unsubscribed")
    ]
    task = SimpleNamespace(
        id="reader",
        constraints={"role": "researcher", "investigation": "investigation", "sources": [c, first]},
        goal="Read the single assigned intent.",
    )
    for key, value in rt.child_env(task).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("FLAGSCALE_TASK_ID", task.id)
    worker = TrainingRuntime(rt.store.root / task.id)
    result = json.loads(Research(worker).execute(action="get", ref=c))
    rows = result["submission_bindings"]["attempts"]
    assert [row["attempt"] for row in rows] == [first]
    coordinator = call("research", "get", ref=c)
    assert [row["attempt"] for row in coordinator["submission_bindings"]["attempts"]] == [
        first,
        hidden,
    ]


def test_projection_failure_after_commit_keeps_receipt(call, rt, monkeypatch):
    import sqlite3

    from flagscale_agent.react.training import tools

    project = tools.with_submission_bindings

    def failed_connection():
        raise sqlite3.OperationalError("not available")

    def failing_snapshot(runtime, result, data):
        with monkeypatch.context() as changed:
            changed.setattr(runtime.store, "connection", failed_connection)
            return project(runtime, result, data)

    monkeypatch.setattr(tools, "with_submission_bindings", failing_snapshot)
    receipt = candidate(call)
    assert receipt["submission_bindings"] == dict(attempts=None, unavailable="OperationalError")
    assert receipt["submit_fields"] == {"candidate": "candidate/B@1"}
    assert rt.store.current("candidate/B") == receipt["ref"]


def test_standalone_prediction_used_as_a_source_is_visible_on_read(call, rt):
    estimate = call(
        "research", "record", kind="prediction", id="standalone", data={"summary": "Estimate"}
    )
    intent = rt.store.record("main", "attempt", "standalone", {}, sources=[estimate["ref"]])
    saved = call("research", "get", ref=estimate["ref"])
    assert saved["submit_fields"] == {"prediction": estimate["ref"]}
    (row,) = saved["submission_bindings"]["attempts"]
    assert row["attempt"] == intent and row["matches_submit_fields"] is True


def test_repeat_predicting_one_version_never_selects_a_candidate_by_citation(call, rt):
    c = candidate(call)["ref"]
    p = forecast(call, c)["ref"]
    repeat = launch(call, "rebuild", log(), prediction=p, sources=[c, p])
    assert repeat["bound_predictions"] == [p] and repeat["candidate"] is None
    [note] = repeat["forecast_warnings"]
    assert p in note and c in note and "未指定" in note and "勿重复提交" in note
    attempt = rt.store.lookup(repeat["attempt"])
    assert "candidate" not in attempt["data"] and c in attempt["links"]["input"]
    assert "forecast_warnings" not in attempt["data"]
    other = call("research", "candidate", id="other", data={"title": "test", "changes": ["trial"]})[
        "ref"
    ]
    mismatch = launch(call, "other", log(), candidate=other, sources=[p])
    [note] = mismatch["forecast_warnings"]
    assert other in note and c in note and mismatch["candidate"] == other
    exact = launch(call, "same", log(), candidate=c, prediction=p)
    assert exact["bound_predictions"] == [p] and "forecast_warnings" not in exact
    call("experiment", "release", **LEASE)
