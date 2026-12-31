"""Offline research guard integration through the same Runtime, ledger and tools as the agent."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from .test_runtime import rt as rt
from flagscale_agent.react.training.research_guard import ResearchGuard, task_clauses
from flagscale_agent.react.training.runtime import TrainingRuntime
from flagscale_agent.react.training.tools import Research

TASK = "Compare layouts on equal windows."


def objection(packet):
    available = packet["evidence"]
    measured = [ref for ref in available if ref.startswith("measurement/")]
    return {
        "question": "Is a comparable window available?",
        "concern": "The observed scope is limited.",
        "refs": [measured[-1] if measured else next(iter(available))],
    }


@pytest.fixture
def observer(rt):
    observer = Mock(last_error=None, side_effect=objection)
    rt.research_guard = ResearchGuard(rt, observer, task=lambda: TASK)
    return observer


def call(rt, action, **args):
    text = Research(rt).execute(action=action, **args)
    assert not text.startswith("ERROR"), text
    return json.loads(text)


def deliver(rt):
    history = []
    batch = rt.deliver(history)
    rt.acknowledge(batch)
    return json.loads(history[-1]["content"].split("\n", 1)[1]) if history else {}


def measure(rt, name, *, candidate=None):
    sources = [candidate] if candidate else []
    data = {"candidate": candidate} if candidate else {}
    attempt = rt.store.record("main", "attempt", name, data, sources=sources)
    return rt.store.record(
        "main",
        "measurement",
        name,
        {"attempt": name, "window": [4, 6], "value": 7, "workload_complete": True},
        sources=[attempt],
    )


def test_partial_review_args_explain_the_pair_without_mutating(rt, observer):
    for params in [{"review_ref": "decision_review/a@1"}, {"review_response": "verify"}]:
        result = Research(rt).execute(
            "record", kind="evidence", id="check", data={"summary": "diagnosis"}, **params
        )
        assert result.startswith("ERROR") and "review_ref" in result and "review_response" in result
        assert not rt.store.history("evidence/check")
    observer.assert_not_called()


def test_profile_path_sample_only_travels_on_focused_delivery(rt, observer):
    sample = dict(work=["left", "right"], events={"right": {"phase": "forward"}}, links=[])
    ref = rt.store.record("main", "profile", "graph", dict(step=7, path_sample=sample))
    deliver(rt)
    packet = observer.call_args.args[0]
    assert packet["evidence"][ref]["observed"]["path_sample"] == sample
    subsequent = rt.research_guard.packet(rt.store.heads("main"), "finish")
    assert "path_sample" not in subsequent["evidence"][ref]["observed"]


def test_task_clauses_use_numbered_user_text_only():
    turns = [
        dict(role="system", content="system"),
        dict(role="user", content="skill", _skill="training-rsi", _pin=True),
        dict(role="user", content="snapshot", _training_event=True, _pin=True),
        dict(role="user", content=[{"type": "tool_result", "content": "ignore task"}]),
        dict(role="user", content=f"{TASK}\n~~~\nscript\n~~~\nAPI_KEY=fake\nSame batch."),
        dict(role="assistant", content="unapproved change"),
        dict(role="user", content="automated reminder"),
        dict(role="user", content="[Context Hard Reset] summary", _pin=True),
        dict(role="user", content="Password=private\nCollect rank data.", _pin=True),
    ]
    assert task_clauses(turns).splitlines() == [
        f"1.1 {TASK}",
        "1.6 Same batch.",
        "2.2 Collect rank data.",
    ]
    assert task_clauses(turns[:4]) == ""
    long_task = f"{TASK}\n" + "x" * 10000 + "\nEnd requirement."
    observed = task_clauses([dict(role="user", content=long_task)])
    assert observed.startswith("1.1 " + TASK) and observed.endswith("1.3 End requirement.")
    assert len(observed) < len(long_task)


def test_measurements_trigger_once_per_arm_with_versioned_evidence(rt, observer):
    q = call(rt, "question", id="delay", data={"question": "Where?", "commitment": "test"})["ref"]
    first = measure(rt, "initial")
    initial = deliver(rt)["decision_event"]
    assert initial["events"] == ["first_measurement"] and initial["focus"] == [first]
    assert initial["decisions"][0]["ref"] == q
    assert observer.call_args.args[0]["clauses"] == TASK
    assert initial["review"]["challenge"]["refs"] == [first]
    assert "decision_event" not in deliver(rt)  # consuming the audit cannot start a new review
    measure(rt, "repeat")
    assert "decision_event" not in deliver(rt)
    observer.assert_called_once()

    c = call(rt, "candidate", id="b", data={"title": "patch", "changes": ["code"]}, sources=[q])
    second = measure(rt, "b1", candidate=c["ref"])
    view = deliver(rt)["decision_event"]
    assert view["events"] == ["candidate_measurement"] and view["focus"] == [second]
    assert view["review"]["ref"] != initial["review"]["ref"]
    measure(rt, "b2", candidate=c["ref"])
    assert "decision_event" not in deliver(rt)
    assert observer.call_count == 2
    state = call(rt, "decisions")
    assert state["decisions"][0]["actions"] == ["attempt/b1@1", "attempt/b2@1"]
    assert set(state["decisions"][0]["uncited_feedback"]) == {second, "measurement/b2@1"}


def test_answer_followed_by_new_observation_not_poll_or_rewindow(rt, observer):
    first = measure(rt, "first")
    reply = deliver(rt)["decision_event"]["review"]["ref"]
    answer = rt.research_guard.respond(reply, "Recomputed on a common window")
    assert "decision_event" not in deliver(rt)
    rt.store.record("main", "measurement", "other-id", {"attempt": "first", "window": [1, 2]})
    assert "decision_event" not in deliver(rt)
    new = measure(rt, "new")
    view = deliver(rt)["decision_event"]
    assert view["events"] == ["post_review_measurement"] and view["focus"] == [new]
    assert view["after_response"] == answer
    packet = observer.call_args.args[0]
    assert packet["decisions"]["prior_responses"] == ["Recomputed on a common window"]
    assert first in packet["evidence"] and new in packet["evidence"]
    rt.research_guard.respond(view["review"]["ref"], "No change")
    measure(rt, "repeat")
    assert "decision_event" not in deliver(rt)
    assert observer.call_count == 2


def test_first_new_candidate_keeps_existing_review_instead_of_extra_followup(rt, observer):
    measure(rt, "first")
    reply = deliver(rt)["decision_event"]["review"]["ref"]
    rt.research_guard.respond(reply, "Unclear")
    c = call(rt, "candidate", id="new", data={"title": "change", "changes": ["code"]})
    measure(rt, "trial", candidate=c["ref"])
    assert deliver(rt)["decision_event"]["events"] == ["candidate_measurement"]
    measure(rt, "repeat")
    assert "decision_event" not in deliver(rt)
    assert observer.call_count == 2


def test_observer_sees_only_evidence_available_at_review_cut(rt, observer):
    first = measure(rt, "a")
    rows = rt.store.pending("main", "main", all_versions=True)

    def observe(packet):
        # Simulate a worker committing its result while the observer is running.
        rt.store.record("helper", "evidence", "later", {"finding": "new fact"})
        return objection(packet)

    observer.side_effect = observe
    review = deliver(rt)["decision_event"]["review"]
    snapshot = observer.call_args.args[0]
    assert snapshot["decisions"]["measurement_refs"] == [first]
    assert "new fact" not in str(snapshot)
    audit = rt.store.lookup(review["ref"])["data"]
    assert audit["as_of"] == rows[-1]["revision"]
    assert audit["evidence"] == ["attempt/a@1", first]
    assert snapshot["decisions"]["citable_refs"] == audit["evidence"]
    assert "evidence/later@1" not in rt.research_guard.packet(rows, "baseline")["evidence"]
    assert "evidence/later@1" in deliver(rt)["decision_event"]["focus"]
    observer.assert_called_once()


def test_second_device_set_is_visible_without_a_second_model_call(rt, observer):
    def sample(name, devices):
        ref = rt.store.record("main", "attempt", name, {"devices": devices})
        return rt.store.record(
            "main", "measurement", name, {"attempt": name, "window": [4, 6]}, sources=[ref]
        )

    first = sample("first", ["left", "right"])
    initial = deliver(rt)["decision_event"]
    assert initial["focus"] == [first]
    other = sample("other", ["east", "west"])
    event = deliver(rt)["decision_event"]
    assert event["focus"] == [other] and event["events"] == ["measurement_group"]
    assert event["measurement_groups"][other] != initial["measurement_groups"][first]
    sample("repeat", ["west", "east"])
    assert "decision_event" not in deliver(rt)
    observer.assert_called_once()
    packet = rt.research_guard.packet(rt.store.heads("main"), "finish")
    assert (
        packet["evidence"][first]["observed"]["device_group"]
        == initial["measurement_groups"][first]
    )
    assert "left" not in str(packet)  # no raw command or device lists in the prompt


def test_measurement_correction_precedes_new_delivery_and_replaces_focus(rt, observer):
    first = measure(rt, "trial")
    revised = rt.store.record(
        "main", "measurement", "trial", {"attempt": "trial", "value": 9}, expected=1
    )
    initial = deliver(rt)["decision_event"]
    assert initial["focus"] == [revised] and initial["events"] == ["first_measurement"]
    assert first not in observer.call_args.args[0]["evidence"]
    amended = rt.store.record(
        "main", "measurement", "trial", {"attempt": "trial", "value": 12}, expected=2
    )
    correction = deliver(rt)["decision_event"]
    assert correction["focus"] == [amended]
    assert correction["events"] == ["evidence_change"]
    observer.assert_called_once()


def test_source_is_not_a_candidate_assignment_and_late_evidence_is_not_in_packet(rt, observer):
    c = rt.store.record("main", "candidate", "fused", {"title": "fused"})
    a = rt.store.record("main", "attempt", "base", {}, sources=[c])
    base = rt.store.record("main", "measurement", "base", {"attempt": "base"}, sources=[a])
    batch = rt.pending()
    trial = measure(rt, "trial", candidate=c)
    event = rt.research_guard.on_delivery(batch)
    assert event["events"] == ["first_measurement"] and event["focus"] == [base]
    assert trial not in str(observer.call_args.args[0])
    rt.acknowledge(batch)
    follow = deliver(rt)["decision_event"]
    assert follow["events"] == ["candidate_measurement"] and follow["focus"] == [trial]


def test_worker_launch_is_not_a_research_result(rt, observer):
    rt.store.record("runtime", "worker", "launch", {"status": "SPAWNING"})
    assert "decision_event" not in deliver(rt)
    observer.assert_not_called()


def test_unlinked_worker_visible_on_feedback_and_next_review(rt, observer):
    s = rt.store
    delegation = s.record("main", "delegation", "helper", {"role": "attribution"})
    ref = s.record(
        "runtime",
        "worker",
        "helper",
        {"status": "DONE", "self_report": "no trace"},
        sources=[delegation],
    )
    event = deliver(rt)["decision_event"]
    assert event["unlinked_worker_feedback"][ref]["delegation"] == delegation
    assert "decision_event" not in deliver(rt)
    measure(rt, "b")
    deliver(rt)
    packet = observer.call_args.args[0]
    assert ref in packet["decisions"]["unlinked_worker_feedback"]
    call(rt, "question", id="q", data={"question": "What was missing?"}, sources=[ref])
    packet = rt.research_guard.packet(rt.store.heads("main"), "finish")
    assert ref not in packet["decisions"].get("unlinked_worker_feedback", {})


def test_failed_run_and_worker_feedback_are_returned_without_intercepting_operations(rt, observer):
    s = rt.store
    attempt = s.record("main", "attempt", "a", {})
    s.record("observer", "process", "a", {"status": "local_started"}, sources=[attempt])
    assert "decision_event" not in deliver(rt)
    s.record("observer", "settled", "a", {"receipts": {"gpu": {"exit_code": 1}}}, sources=[attempt])
    s.record("runtime", "worker", "w", {"status": "DONE", "self_report": "check timing"})
    view = deliver(rt)["decision_event"]
    assert set(view["events"]) == {"failed_attempt", "worker_feedback"}
    assert set(view["focus"]) == {"settled/a@1", "worker/w@1"}
    assert call(rt, "wait", seconds=0) == {"timeout": True}
    call(rt, "status")
    for outcome in ("blocked", "paused"):
        assert call(rt, "finish", outcome=outcome, summary="Recover")["outcome"] == outcome
    observer.assert_not_called()


def test_unlinked_commitment_can_prompt_wait_once_without_blocking_tools(rt, observer):
    q = call(rt, "question", id="delay", data={"commitment": "Look for a wait edge."})["ref"]
    guard = rt.research_guard

    def check(name, action, **args):
        return guard.check_pre(
            SimpleNamespace(tool_name=name, tool_args={"action": action, **args})
        )

    for action in ("submit", "status", "release", "wait"):
        assert check("experiment", action) is None
    assert check("dispatch_many", "poll", wait=False) is None
    note = check("research", "wait")
    assert note.action == "inject" and q in note.message
    assert check("dispatch_many", "poll", wait=True) is None
    call(
        rt, "question", id="delay", expected=1, data={"commitment": "later", "disposition": "defer"}
    )
    assert check("research", "wait") is None
    other = call(rt, "question", id="other", data={"commitment": "test"})["ref"]
    rt.store.record("main", "attempt", "test", {}, sources=[other])
    assert check("research", "wait") is None
    observer.assert_not_called()


def test_unacknowledged_event_can_be_recovered_without_reissuing_the_review(rt, observer):
    measure(rt, "a")
    history = []
    rt.deliver(history)  # model request interrupted, no successful acknowledgement
    event = json.loads(history[-1]["content"].split("\n", 1)[1])["decision_event"]
    ref = event["review"]["ref"]
    resumed = TrainingRuntime(rt.session_dir)
    resumed.research_guard = ResearchGuard(resumed, observer, task=lambda: TASK)
    assert deliver(resumed)["decision_event"]["unanswered_reviews"] == [ref]
    assert call(resumed, "decisions")["reviews"][ref]["challenge"] == event["review"]["challenge"]
    observer.assert_called_once()


def test_profile_and_point_coalesce_without_replaying_on_unchanged_evidence(rt, observer):
    profile = rt.store.record("main", "profile", "step", {"ranks": [0]})
    point = call(rt, "point", id="p", data={"title": "gap", "evidence": [profile]})["ref"]
    view = deliver(rt)["decision_event"]
    assert set(view["events"]) == {"profile", "point"}
    assert set(view["focus"]) == {profile, point}
    assert "decision_event" not in deliver(rt)
    observer.assert_called_once()
    updated = rt.store.record("main", "profile", "step", {"ranks": [0, 1]}, expected=1)
    assert deliver(rt)["decision_event"]["focus"] == [updated]
    assert observer.call_count == 2
    assert profile not in observer.call_args.args[0]["evidence"]


@pytest.mark.parametrize("linked", [False, True])
def test_first_question_judgment_with_a_reference_is_advisory_and_not_repeated(
    rt, observer, linked
):
    ref = rt.store.record(
        "main", "measurement", "first", {"status": "reference", "attempt": "first"}
    )
    deliver(rt)
    observer.reset_mock()
    original = call(rt, "question", id="timing", data={"question": "Which layout?"})["ref"]
    assert "decision_event" not in deliver(rt)
    update = call(
        rt,
        "evolve",
        ref=original,
        data={"judgment": f"Consider {ref}."},
        sources=[ref] if linked else [],
    )
    q = update["ref"]
    event = deliver(rt)["decision_event"]
    assert event["events"] == ["reference_judgment"]
    citations = {q: {ref: "linked" if linked else "mentioned_only"}}
    assert event["reference_judgments"] == citations
    assert set(event["focus"]) == {q, ref}
    assert observer.call_args.args[0]["decisions"]["reference_judgments"] == citations
    assert rt.store.lookup(event["review"]["ref"])["data"]["reference_judgments"] == citations
    assert (ref in rt.store.lookup(q)["links"]["input"]) == linked
    assert not rt.store.history("baseline/A")
    rt.research_guard = ResearchGuard(rt, observer, task=lambda: TASK)
    call(rt, "evolve", ref=q, data={"disposition": "Continue exploring."})
    assert "decision_event" not in deliver(rt)
    observer.assert_called_once()


def test_judgment_skips_superseded_references_and_existing_baselines(rt, observer):
    s = rt.store
    ref = s.record("main", "measurement", "m", {"status": "reference"})
    latest = s.record("main", "measurement", "m", {"status": "reference"}, expected=1)
    deliver(rt)
    observer.reset_mock()
    call(rt, "question", id="old", data={"judgment": f"Previous {ref}"})
    assert "decision_event" not in deliver(rt)
    s.record("main", "baseline", "A", {"summary": "already registered"}, sources=[latest])
    call(rt, "question", id="new", data={"disposition": f"Consider {latest}"})
    assert "decision_event" not in deliver(rt)
    observer.assert_not_called()


def test_question_mentions_do_not_create_links_or_infer_evidence(rt):
    old = rt.store.record("main", "evidence", "old", {"summary": "previous"})
    observed = measure(rt, "base10")
    first = call(rt, "question", id="gap", data={"question": "Why slower?"}, sources=[old])
    text = f"{observed}：see {observed}. Earlier {old}, file /tmp/attempt/not-a-link@1."
    new = call(rt, "evolve", ref=first["ref"], data={"judgment": text})
    assert new["unlinked_mentions"] == [observed]
    assert "sources" in new["warnings"][-1]
    assert observed not in rt.store.lookup(new["ref"])["links"]["input"]
    linked = call(
        rt, "evolve", ref=new["ref"], data={"reason": "Checked input"}, sources=[old, observed]
    )
    assert "unlinked_mentions" not in linked
    assert observed in rt.store.lookup(linked["ref"])["links"]["input"]
    pending = call(
        rt, "record", kind="evidence", id="note", data={"summary": "Pending measurement/unseen@3"}
    )
    assert pending["unlinked_mentions"] == ["measurement/unseen@3"]
    assert not rt.store.history("measurement/unseen")


def test_evolve_and_review_reply_commit_together(rt, observer):
    ref = measure(rt, "a")
    q = call(rt, "question", id="gap", data={"question": "Why slower?"}, sources=[ref])["ref"]
    held = call(rt, "record", kind="baseline", id="base", sources=[ref], data={"summary": "A"})
    review = held["review_ref"]
    args = dict(
        ref=q,
        data={"next_test": "Repeat without extra capture."},
        review_ref=review,
        review_response="Check the timing gap.",
    )
    assert Research(rt).execute("evolve", **args, extra=True).startswith("ERROR")
    assert len(rt.store.history(review)) == len(rt.store.history(q)) == 1
    updated = call(rt, "evolve", **args)["ref"]
    assert updated == "question/gap@2"
    assert rt.store.lookup(updated)["data"]["next_test"] == args["data"]["next_test"]
    assert rt.store.history(review)[-1]["data"]["response"] == args["review_response"]
    assert "review_response" not in rt.store.lookup(updated)["data"]


def test_baseline_can_change_before_commit_and_response_survives_restart(rt, observer):
    ref = measure(rt, "a")
    proposal = dict(id="baseline", kind="baseline", sources=[ref], data={"summary": "winner"})
    held = call(rt, "record", **proposal)
    assert held["committed"] is False and held["challenge"]["refs"] == [ref]
    assert rt.store.history("baseline/baseline") == []
    assert rt.finish is None
    assert observer.call_args.args[0]["proposed"]["data"]["summary"] == "winner"

    resumed = TrainingRuntime(rt.session_dir)
    resumed.research_guard = ResearchGuard(resumed, observer, task=lambda: TASK)
    review = held["review_ref"]
    answer = "Keep a provisional reference only."
    proposal["data"] = {"summary": "provisional reference"}
    committed = call(resumed, "record", **proposal, review_ref=review, review_response=answer)
    assert resumed.store.lookup(committed["ref"])["data"] == proposal["data"]
    observer.assert_called_once()
    versions = resumed.store.history(review)
    assert len(versions) == 2
    assert "response" not in versions[0]["data"]
    assert versions[1]["data"]["response"] == answer
    decisions = call(resumed, "decisions")
    assert list(decisions["reviews"]) == [versions[1]["ref"]]
    assert decisions["reviews"][versions[1]["ref"]]["challenge"] == held["challenge"]


def test_order_on_declaration_and_read_does_not_reorder_or_enforce_a_design(rt, observer):
    chronological = [measure(rt, n) for n in ["s1", "s2", "s3", "s4"]]
    selected = chronological[:2] + chronological[2:][::-1]
    proposal = dict(id="design", kind="baseline", sources=selected, data={"summary": "paired"})
    review = call(rt, "record", **proposal)
    order = review["measurement_order"]
    assert order["submitted_order"] == chronological and order["source_order"] == selected
    assert order["same_order"] is False
    assert observer.call_args.args[0]["decisions"]["measurement_order"] == order
    assert rt.store.lookup(review["review_ref"])["data"]["measurement_order"] == order
    committed = call(
        rt,
        "record",
        **proposal,
        review_ref=review["review_ref"],
        review_response="The list groups comparable samples; no claim of run order.",
    )
    ref = committed["ref"]
    assert committed["measurement_links"]["measurement_order"] == order
    assert call(rt, "get", ref=ref)["measurement_links"]["measurement_order"] == order
    assert rt.store.lookup(ref)["links"]["input"] == selected
    assert "measurement_order" not in rt.store.lookup(ref)["data"]
    packet = rt.research_guard.packet(rt.store.heads("main"), "finish")
    assert packet["evidence"][ref]["observed"]["measurement_order"] == order
    observer.assert_called_once()


def test_finish_review_precedes_publication_and_cannot_be_repeated_by_rewording(
    rt, observer, monkeypatch
):
    rt.store.record("main", "evidence", "sample", {"summary": "partial coverage"})
    draft = rt.store.root / "delivery" / "REPORT.md"
    draft.parent.mkdir(exist_ok=True)
    draft.write_text("secret draft measurement/finalB@1")
    publish = Mock(return_value="delivered")
    monkeypatch.setattr("flagscale_agent.react.training.tools.finish", publish)
    held = call(rt, "finish", outcome="complete", summary="Finished")
    assert held["committed"] is False and rt.finish is None
    assert held["draft_check"]["unregistered"] == ["measurement/finalB@1"]
    assert "secret draft" not in str(held) and "secret draft" not in str(observer.call_args)
    draft.unlink()
    publish.assert_not_called()
    # A response can live on the research question the challenge changed.
    call(
        rt,
        "question",
        id="scope",
        data={"question": "Scope?", "disposition": "defer"},
        review_ref=held["review_ref"],
        review_response="Limit the conclusion to the sample",
    )
    assert rt.finish is None
    result = call(rt, "finish", outcome="complete", summary="Coverage remains partial")
    publish.assert_called_once_with(rt, "complete", "Coverage remains partial")
    assert result["summary"] == "delivered" and rt.finish == ("complete", "delivered")
    observer.assert_called_once()


@pytest.mark.parametrize("error", ["disabled", "timeout", "unavailable", None])
def test_unavailable_or_silent_observer_preserves_declaration_and_audit(rt, observer, error):
    rt.store.record("main", "evidence", "sample", {"summary": "partial coverage"})
    observer.side_effect = RuntimeError("sensitive data") if error == "unavailable" else None
    observer.return_value = None
    observer.last_error = error
    result = call(rt, "record", kind="baseline", id="a", data={"summary": "first"})
    assert result["ref"] == "baseline/a@1"
    [review] = call(rt, "decisions")["reviews"].values()
    assert review.get("observer_error") == error
    assert "challenge" not in review and "sensitive data" not in str(review)


def test_review_validation_visible_without_model_text(rt, observer):
    observer.rejections = ("references",)
    measure(rt, "test")
    event = deliver(rt)
    [review] = call(rt, "decisions")["reviews"].values()
    assert review["observer_rejections"] == ["references"]
    assert review["challenge"]["refs"] == ["measurement/test@1"]
    assert "observer_rejections" in str(event)


def test_protected_review_receipts_and_worker_visibility(rt, observer, monkeypatch):
    evidence = measure(rt, "main")
    held = call(rt, "record", id="a", kind="baseline", data={"summary": "winner"})
    contract = SimpleNamespace(
        id="helper",
        goal="verify",
        constraints={"role": "attribution", "sources": [evidence]},
    )
    for key, value in rt.child_env(contract).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("FLAGSCALE_TASK_ID", contract.id)
    worker = TrainingRuntime(rt.store.root / contract.id)
    for runtime in (rt, worker):
        forged = Research(runtime).execute("record", kind="decision_review", id="fake", data={})
        assert forged.startswith("ERROR") and "reserved" in forged
    assert worker.research_guard is None
    assert "decision_event" not in deliver(worker)
    assert held["review_ref"] not in str(call(worker, "decisions"))
    tampered = Research(worker).execute(
        "question",
        id="outside",
        data={"question": "why?"},
        review_ref=held["review_ref"],
        review_response="accept",
    )
    assert tampered.startswith("ERROR")
    assert len(rt.store.history(held["review_ref"])) == 1
    observer.assert_called_once()


def test_wait_returns_control_before_sleep_only_once(rt, observer, monkeypatch):
    call(rt, "question", id="a", data={"commitment": "investigate"})
    deliver(rt)
    ctx = SimpleNamespace(tool_name="research", tool_args={"action": "wait"})
    assert rt.research_guard.check_pre(ctx).action == "inject"
    assert call(rt, "wait", seconds=30)["waited"] is False
    assert not rt.research_guard.check_pre(ctx)
    assert call(rt, "wait", seconds=0) == {"timeout": True}
    observer.assert_not_called()


def test_only_decision_request_gets_the_mode_marker_and_no_untrusted_text(rt, observer):
    rt.store.record("main", "point", "p", {"title": "untrusted worker text"})
    history = [{"role": "system", "content": "root"}]
    batch = rt.deliver(history)
    sent = rt.request_context(history)
    assert "研究决策" in sent[0]["content"]
    assert "untrusted worker text" not in sent[0]["content"]
    assert "untrusted worker text" in sent[1]["content"]
    assert history[0]["content"] == "root"
    rt.acknowledge(batch)
    rt.deliver(history)
    assert rt.request_context(history) is history


def test_corrections_are_visible_but_replaced_evidence_is_not_current(rt, observer):
    old = rt.store.record("main", "evidence", "scope", {"summary": "A"})
    call(rt, "point", id="changed", data={"summary": "before"}, sources=[old])
    new = rt.store.record("main", "evidence", "scope", {"summary": "B"}, expected=1)
    deliver(rt)
    packet = observer.call_args.args[0]
    assert packet["decisions"]["revised_inputs"] == {old: new}
    assert new in packet["evidence"] and old not in packet["evidence"]


def test_review_timeout_visible_on_delivery_without_bypassing_validation(rt, observer, monkeypatch):
    measure(rt, "a")
    observer.side_effect = None
    observer.return_value = None
    observer.last_error = "timeout"
    published = Mock(return_value="checked")
    monkeypatch.setattr("flagscale_agent.react.training.tools.finish", published)
    result = call(rt, "finish", outcome="complete", summary="test")
    assert result["summary"].startswith("checked")
    assert "timeout" in result["summary"]
    assert "decision_review/" in result["summary"]
    published.assert_called_once_with(rt, "complete", "test")


def test_bound_cost_reaches_existing_review_without_substituting_revisions(rt, observer):
    def write(kind, key, data, **kwargs):
        return rt.store.record("main", kind, key, data, **kwargs)

    base = write("attempt", "base", {})
    m = write(
        "measurement",
        "base",
        dict(attempt="base", evidence=dict(gtp_bounds=dict(ep=8, etp=2, mean_rows=2048))),
        sources=[base],
    )
    study = dict(
        action="cost",
        observed=m,
        result=dict(
            reference="a",
            rows=dict(a=dict(delta_ms=0, delta_bytes=0), b=dict(delta_ms=-50, delta_bytes=9)),
            screen=dict(by_step_ms=["b", "a"], oom_vs_headroom_bytes={"b": 40}),
        ),
    )
    source = write("evidence", "model", dict(cost_study=study), sources=[m])
    candidate = write("candidate", "test", dict(title="trial"), sources=[source])
    trial = measure(rt, "trial", candidate=candidate)
    direct = write("attempt", "direct", {}, sources=[source])
    matched = write("measurement", "direct", dict(attempt="direct"), sources=[direct])
    mismatched = write("measurement", "mismatch", dict(attempt="different"), sources=[direct])
    for i in range(15):
        write("evidence", f"later{i}", {"summary": "unrelated"})

    def packet(ref):
        rows = rt.store.pending("main", "main", all_versions=True)
        return rt.research_guard.packet(rows, "candidate_measurement", focus=[ref])["evidence"]

    first = packet(m)
    assert first[m]["observed"]["automatic_gtp"]["mean_rows"] == 2048
    assert source not in first
    direct_view = packet(matched)
    assert direct_view[direct]["sources"] == [source]
    assert direct_view[source]["observed"]["formula_estimate"]["observed"] == m
    assert source not in packet(mismatched)
    view = packet(trial)
    assert view["attempt/trial@1"]["sources"] == [candidate]
    assert view[candidate]["sources"] == [source]
    estimate = view[source]["observed"]["formula_estimate"]
    assert estimate["oom_vs_headroom_bytes"] == {"b": 40}
    assert estimate["vs_reference"]["b"] == dict(delta_ms=-50, delta_bytes=9)
    assert source not in packet(measure(rt, "other"))
    write("measurement", "base", dict(attempt="base"), expected=1, sources=[base])
    assert source not in packet(trial)
    assert source not in packet(matched)
    newer = write("evidence", "model", dict(cost_study=study), expected=1, sources=[source])
    latest = packet(trial)
    assert source not in latest and "formula_estimate" not in latest.get(newer, {}).get(
        "observed", {}
    )
    observer.assert_not_called()


def test_report_result_reference_warns_before_settlement_without_promoting_a_draft(rt, observer):
    a = rt.store.record("main", "attempt", "finalB", {})
    g = rt.research_guard
    ref = "measurement/finalB@1"
    ctx = SimpleNamespace(
        tool_name="write_file",
        tool_args=dict(path="delivery/REPORT.md", content=f"见 `{ref}`，退出 0。"),
        tool_result="Wrote 32 chars to delivery/REPORT.md",
    )
    before = rt.store.heads("main")
    warning = g.check_post(ctx)
    assert warning.action == "inject" and ref in warning.message
    assert rt.store.heads("main") == before
    rt.store.record(
        "observer", "settled", "finalB", {"receipts": {"n": {"exit_code": 1}}}, sources=[a]
    )
    assert ref in g.check_post(ctx).message
    ctx.tool_result = "ERROR: write failed"
    assert not g.check_post(ctx)
    ctx.tool_result = "Successfully edited delivery/REPORT.md"
    ctx.tool_name = "edit_file"
    ctx.tool_args = dict(
        path="delivery/REPORT.md", old_string=ref, new_string="只确认 settled/finalB@1"
    )
    assert not g.check_post(ctx)
    ctx.tool_args.update(new_string="settled/finalB@2 待查")
    assert "settled/finalB@2" in g.check_post(ctx).message
    ctx.tool_args.update(path="driver.py")
    assert not g.check_post(ctx)
    observer.assert_not_called()


def test_publish_rechecks_shell_edited_draft_without_importing_claims(rt):
    from flagscale_agent.react.training import reporting

    folder = rt.store.root / "delivery"
    folder.mkdir()
    target = folder / "REPORT.md"
    draft = "secret\n新表 measurement/finalB2@1\n旧段 measurement/finalB@1\n"
    target.write_text(draft)
    generated = reporting.publish(rt)
    assert set(generated["draft_check"]["unregistered"]) == {
        "measurement/finalB2@1",
        "measurement/finalB@1",
    }
    assert target.read_text() == draft and "secret" not in str(generated)
    assert "finalB" not in (folder / "measurements.json").read_text()
    assert "draft_check" not in rt.store.lookup(generated["ref"])["data"]
    rt.store.record("main", "measurement", "finalB2", {})
    assert reporting.draft_references(rt.store)["draft_check"]["unregistered"] == [
        "measurement/finalB@1"
    ]
    target.unlink()
    outside = rt.store.root / "other.md"
    outside.write_text(draft)
    target.symlink_to(outside)
    assert not reporting.draft_references(rt.store)


@pytest.mark.parametrize("outcome", ["blocked", "paused", "complete"])
def test_finish_surfaces_only_outstanding_draft_references_without_a_new_gate(rt, outcome):
    from flagscale_agent.react.training import reporting

    target = rt.store.root / "delivery" / "REPORT.md"
    target.parent.mkdir(exist_ok=True)
    target.write_text("secret text measurement/finalB@1")
    result = reporting.finish(rt, outcome, "summary")
    assert "measurement/finalB@1" in result and "secret text" not in result
    assert not rt.store.heads("main")
    target.write_text("corrected")
    assert "REPORT.md" not in reporting.finish(rt, outcome, "summary")


def test_complete_keeps_generated_result_separate_from_draft_warning(rt, monkeypatch):
    from flagscale_agent.react.training import reporting

    rt.store.record("main", "attempt", "test", {})
    report = dict(
        markdown="actual records",
        path="measurements.md",
        draft_check={"unregistered": ["measurement/finalB@1"]},
    )
    monkeypatch.setattr(reporting, "publish", Mock(return_value=report))
    result = reporting.finish(rt, "complete", "summary")
    assert "actual records" in result and "measurement/finalB@1" in result
    assert report["markdown"] == "actual records"
