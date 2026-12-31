"""Offline tests for the research loop. Choices in these scenarios are made by the caller."""

import json
from types import SimpleNamespace

from .test_runtime import rt as rt
from flagscale_agent.react.multi_agent.contract import Contract
from flagscale_agent.react.training.runtime import TrainingRuntime
from flagscale_agent.react.training.store import objects
from flagscale_agent.react.training.tools import Research


def call(runtime, action, **kw):
    output = Research(runtime).execute(action, **kw)
    assert not output.startswith("ERROR"), output
    return json.loads(output)


def packet(rt, history=None):
    history = history if history is not None else []
    batch = rt.deliver(history)
    body = json.loads(history[-1]["content"].split("\n", 1)[1])
    rt.acknowledge(batch)
    return body


def test_revised_evidence_appears_at_decision_and_recovery_without_rewriting_inputs(rt):
    class History(list):
        context_revision = 0

    h = History()
    s = rt.store
    first = s.record("main", "evidence", "timer", {"summary": "max=cost"})
    p = call(rt, "point", id="batch", data={"title": "larger batches", "evidence": [first]})["ref"]
    initial = call(
        rt,
        "question",
        id="delay",
        investigation="latency",
        data={
            "question": "Who stalls the update?",
            "status": "under dispute",
            "alternatives": ["uncovered work", "overlap"],
            "next_test": "consumer trace",
        },
        sources=[p, first],
    )
    q = initial["ref"]
    packet(rt, h)
    new = s.record("main", "evidence", "timer", {"gaps": ["unknown overlap"]}, expected=1)
    review = packet(rt, h)["research_context"]
    assert set(review["revised_inputs"][first]["cited_by"]) == {p, q}
    assert review["topics"][new]["gaps"] == ["unknown overlap"]
    assert review["topics"][q]["next_test"] == "consumer trace"
    assert not rt.deliver(h)
    h.context_revision += 1
    assert packet(rt, h)["snapshot"]["research_context"] == review
    assert s.lookup(p)["links"]["input"] == [first]
    assert s.current("question/delay") == q
    # No obligation to settle the issue, change strategy or split a combined proposal.
    trial = call(
        rt,
        "candidate",
        id="combined",
        data={
            "title": "joint change",
            "points": [p],
            "changes": {"patch": "stream", "layout": "new"},
        },
        sources=[q],
    )
    assert trial["linked_questions"]["questions"][new]["revises_inputs"] == [first]
    forecast = call(
        rt,
        "record",
        kind="prediction",
        id="f",
        data={"candidate": trial["ref"], "hypothesis": "arbitrary"},
    )
    assert q in forecast["linked_questions"]["questions"]
    assert not s.history("delegation/batch")
    followup = call(
        rt,
        "question",
        id="delay",
        expected=1,
        sources=[p, new],
        data={
            "question": "Who stalls the update?",
            "judgment": "keep the test",
            "status": "awaiting a sample",
            "reason": "memory claim still testable",
            "revisit": "event trace available",
        },
    )
    assert followup["investigation"] == "latency"
    state = call(rt, "questions")
    assert state[followup["ref"]]["reason"] == "memory claim still testable"
    assert q not in state
    handoff = call(rt, **{k: v for k, v in initial["read_only_query"].items() if k != "tool"})
    assert handoff["research_context"]["revised_inputs"][first]["joint_judgments"][p] == [
        followup["ref"]
    ]
    assert "version conflict" in Research(rt).execute("question", id="delay", data={}, expected=1)
    assert len(s.history("question/delay")) == 2


def test_successor_receives_worker_evidence_and_later_revision_without_private_notes(
    rt, monkeypatch
):
    s = rt.store
    original = s.record("main", "evidence", "a", {"summary": "raw"})
    q = call(
        rt, "question", id="latency", data={"question": "which dependency?"}, sources=[original]
    )
    assert q["investigation"] == "latency"

    def worker(key, role, sources):
        contract = SimpleNamespace(
            id=key,
            goal="investigate",
            constraints=dict(role=role, investigation="latency", sources=sources),
        )
        for k, v in rt.child_env(contract).items():
            monkeypatch.setenv(k, v)
        monkeypatch.setenv("FLAGSCALE_TASK_ID", key)
        return TrainingRuntime(s.root / key)

    first = worker("old", "experiment", [q["ref"], original])
    first.grant = {"owner": "previous", "devices": ["d"]}
    result = call(
        first,
        "record",
        kind="evidence",
        id="finding",
        data={"gaps": ["rank unknown"]},
        sources=[q["ref"]],
    )["ref"]
    first.checkpoint("private note", sources=[result])
    done = s.record("runtime", "worker", "old", {"status": "DONE"}, sources=["delegation/old@1"])
    s.record("main", "issue", "other", {"question": "unrelated"})
    changed = s.record("main", "evidence", "a", {"gaps": ["different rank"]}, expected=1)
    successor = worker("successor", "attribution", [q["ref"], changed])
    initial = packet(successor)["snapshot"]
    brief = initial["handoff"]
    prior = brief["contracts"]["delegation/old@1"]
    assert prior["worker"] == done and prior["status"] == "DONE"
    assert prior["contributions"] == [result]
    assert prior["revised_inputs"] == {original: changed}
    assert prior["later_record_count"] == 1 and "since_worker_record" not in prior
    assert initial["submit_grant"] is None
    assert "private note" not in json.dumps(initial)
    assert "unrelated" not in json.dumps(initial)
    assert "status" not in call(successor, "questions")[q["ref"]]
    assert Research(successor).execute("handoff", investigation="other").startswith("ERROR")
    assert Research(successor).execute("handoff", investigation="main").startswith("ERROR")
    before = s.heads("latency")
    detail = call(successor, "handoff")
    assert "checkpoint/" not in json.dumps(detail)
    previous = detail["contracts"]["delegation/old@1"]
    assert previous.pop("since_worker_record") == [changed]
    assert prior == previous and s.heads("latency") == before
    response = call(
        successor,
        "record",
        kind="evidence",
        id="test",
        data={"judgment": "cannot distinguish"},
        sources=[changed, q["ref"], result],
    )
    assert response["ref"] in call(rt, "handoff", investigation="latency")["records"]
    assert response["ref"] in call(rt, "questions")[q["ref"]]["used_by"]


def test_unlinked_local_success_does_not_hide_the_wider_question_or_decide_it(rt):
    question = call(
        rt,
        "question",
        id="throughput",
        data={"question": "what delays the consumer?", "status": "waiting"},
    )["ref"]
    packet(rt)
    rt.store.record("main", "measurement", "local", {"value": 4, "status": "checked"})
    incoming = packet(rt)["research_context"]
    assert incoming["topics"][question]["status"] == "waiting"
    assert not incoming["revised_inputs"]
    assert not rt.store.investigations()
    assert not objects.research_context([])


def test_revision_of_a_fact_without_an_explicit_question_still_reaches_prediction(rt):
    s = rt.store
    v1 = s.record("main", "evidence", "observed", {"summary": "early"})
    p = call(rt, "point", id="consumer", data={"title": "candidate change"}, sources=[v1])
    c = call(
        rt,
        "candidate",
        id="joint",
        data={"title": "mix", "changes": "prototype", "points": [p["ref"]]},
    )
    v2 = s.record("main", "evidence", "observed", {"summary": "counterexample"}, expected=1)
    prediction = call(
        rt,
        "record",
        kind="prediction",
        id="joint",
        data={"candidate": c["ref"], "hypothesis": "revise later"},
    )
    assert prediction["linked_questions"]["revised_inputs"] == {v1: v2}
    assert call(rt, "questions") == {}
    assert call(rt, "board")["prediction"][0]["upstream_changes"] == {v1: v2}
    assert s.lookup(p["ref"])["links"]["input"] == [v1]


def test_shared_input_is_not_assignment_and_does_not_grant_access(rt):
    s = rt.store
    raw = s.record("main", "evidence", "timers", {"summary": "aggregate only"})
    q = call(rt, "question", id="critical", data={"question": "which rank?"}, sources=[raw])["ref"]
    local = call(rt, "point", id="local", data={"title": "local change"}, sources=[raw])
    assert not local["linked_questions"]["questions"]
    assert local["linked_questions"]["shared_inputs"][q] == {
        "investigation": "critical",
        "sources": [raw],
    }
    s.delegate("one", dict(role="researcher", investigation="separate", sources=[raw]), "scope A")
    s.delegate(
        "two", dict(role="attribution", investigation="critical", sources=[q, raw]), "scope B"
    )
    ctx = rt.summary(compact=True)["research_context"]["topics"][q]
    assert ctx["delegated_to"] == ["delegation/two@1"]
    assert ctx["shared_input_delegations"] == ["delegation/one@1"]
    assert q not in objects.stated_questions(s.heads("separate"))
    assert s.lookup("delegation/one@1")["links"]["input"] == [raw]
    q2 = call(rt, "question", id="critical", data={"status": "reopened"}, expected=1)["ref"]
    prior = call(rt, "handoff", investigation="critical")["contracts"]["delegation/two@1"]
    assert prior["revised_inputs"][q] == q2
    assert s.current("question/critical") == q2
    assert s.lookup("delegation/two@1")["links"]["input"] == [q, raw]


def test_late_worker_return_surfaces_prior_revision_even_after_ack(rt):
    s = rt.store
    old = s.record("main", "evidence", "profile", {"summary": "early reconstruction"})
    point = call(rt, "point", id="exposure", data={"title": "compare timing"}, sources=[old])["ref"]
    s.delegate(
        "audit", dict(role="attribution", investigation="analysis", sources=[point]), "trace"
    )
    packet(rt)
    new = s.record("main", "evidence", "profile", {"summary": "missing events"}, expected=1)
    assert old in packet(rt)["research_context"]["revised_inputs"]
    assert not rt.deliver([])
    s.record("main", "evidence", "unrelated", {"summary": "another investigation"})
    assert "research_context" not in packet(rt)
    s.record("runtime", "worker", "audit", {"status": "DONE"}, sources=["delegation/audit@1"])
    ctx = packet(rt)["research_context"]
    assert ctx["revised_inputs"] == {old: {"current": new, "cited_by": [point]}}
    assert not ctx["topics"] and not rt.deliver([])
    assert s.current("point/exposure") == point


def test_native_result_is_available_as_self_report_when_no_worker_note(rt):
    q = call(rt, "question", id="trace", data={"status": "unknown"})["ref"]
    output = str(rt.store.root / "search" / "report.md")
    c = Contract.build(
        goal="check same-step events",
        constraints=dict(
            role="attribution",
            investigation="trace",
            sources=[q],
            writable=[str(rt.store.root / "search")],
        ),
        acceptance=[dict(check="test -s report.md")],
        output_ptr=output,
    )
    rt.child_env(c)
    rt.ledger.create(c)
    rt.ledger.transition(c.id, "RUNNING")
    rt.ledger.write_result(
        c.id,
        dict(
            summary="unconfirmed overlap",
            output_ptr=output,
            claim={"goal_met": True},
            files_written=["other"],
        ),
    )
    packet(rt)
    rt.ledger.transition(c.id, "DONE")
    packet(rt)
    contract = call(rt, "handoff", investigation="trace")["contracts"][f"delegation/{c.id}@1"]
    assert contract["contributions"] == []
    assert contract["self_report"] == "unconfirmed overlap"
    assert contract["status"] == "DONE"
    saved = call(rt, "get", ref=contract["self_report_query"]["ref"])["data"]
    assert saved["self_report"] == contract["self_report"]
    assert "claim" not in saved and "files_written" not in saved
    assert call(rt, "questions")[q]["status"] == "unknown"
    assert not rt.deliver([])


def test_revision_can_keep_replace_or_remove_question_text_without_reviving_judgment(rt):
    old = rt.store.record("main", "evidence", "prior", {"summary": "first interpretation"})
    call(
        rt,
        "question",
        id="root",
        data={
            "question": "A?",
            "status": "unclear",
            "judgment": "prior guess",
            "next_test": "sample",
        },
        sources=[old],
    )
    revised = call(rt, "question", id="root", expected=1, data={"reason": "new evidence"})
    saved = rt.store.lookup(revised["ref"])
    assert saved["data"] == {"question": "A?", "reason": "new evidence", "investigation": "root"}
    assert not saved["links"]
    call(rt, "question", id="root", expected=2, data={"question": "B?"})
    assert call(rt, "questions")["question/root@3"]["question"] == "B?"
    call(rt, "question", id="root", expected=3, data={"question": None})
    assert call(rt, "questions")["question/root@4"]["question"] is None
