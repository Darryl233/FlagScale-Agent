"""Stable researcher addresses, fresh authority, durable coordinator correspondence."""

import json

import pytest

from . import test_continuity as c, test_layered as layer
from flagscale_agent.react.training.tools import Research
from flagscale_agent.react.training.workflow import Workflow

flow = c.flow
study = c.study
layered = layer.layered


def ask(study, action="message", **kwargs):
    result = Research(study.rt).execute(action, **kwargs)
    assert not result.startswith("ERROR"), result
    return json.loads(result)


@pytest.fixture
def first(study, tmp_path, monkeypatch):
    base = c.outcome(study.rt.store, "base", [])
    return c.launch(
        study,
        monkeypatch,
        tmp_path,
        investigation="latency",
        goal="explain latency",
        sources=[base],
    )


def test_two_questions_queued_while_busy_fifo_recovery_same_session(
    first, study, monkeypatch, tmp_path
):
    s = study.rt.store
    question = dict(to=first.actor, message="why?", write_id="msg1")
    one = ask(study, **question)
    assert one["status"] == "queued" and ask(study, **question) == one
    assert ask(study, to="latency", message="compare")["status"] == "queued"
    assert ask(study, "team")["researchers"][0]["pending"] == 2
    assert len(study.tools.calls) == 1
    assert "write_id" in Research(study.rt).execute("message", **dict(question, message="other"))
    assert "wait" in Research(study.rt).execute("close", to=first.actor, message="enough")
    result = c.send(first)
    study = Workflow.bind(study.rt, study.tools, c.TASK)
    study.rt.workflow = study
    study.deliver([], {}, True)
    assert len(study.tools.calls) == 2
    assert "why?" in study.tools.calls[1]["goal"]
    assert result in study.tools.calls[1]["constraints"]["sources"]
    second = c.launch(study, monkeypatch, tmp_path)
    assert c.receive(second)["researcher"] == first.actor
    second_reply = c.send(second, next_test="compare the residual")
    c.update(study, second_reply)
    assert len(study.tools.calls) == 3
    assert "compare" in study.tools.calls[2]["goal"]
    assert second_reply in study.tools.calls[2]["constraints"]["sources"]
    assert len({d["output_ptr"] for d in study.tools.calls}) == 3
    assert all("submit" not in d["constraints"] for d in study.tools.calls)
    third = c.launch(study, monkeypatch, tmp_path)
    last = c.send(third)
    view = c.update(study, last)
    assert view["new_reports"][0]["reply_to"] == first.actor
    assert ask(study, **question)["delegation"] == f"delegation/{second.actor}@1"
    [owner] = ask(study, "team")["researchers"]
    assert owner["status"] == "waiting" and owner["target"].startswith("explain latency")
    assert owner["turns"] == 3 and owner["to"] == first.actor
    assert s.lookup(owner["delegation"])["data"]["session_id"] == first.actor
    assert len(study.tools.calls) == 3


def test_ref_goes_to_author_not_shared_input_or_sibling(first, study, monkeypatch, tmp_path):
    r = Research(study.rt)
    shared = "measurement/base@1"
    other = c.launch(
        study, monkeypatch, tmp_path, goal="other", investigation="other", sources=[shared]
    )
    item = c.authored(first, "candidate", "mine", {"changes": "x"})
    receipt = c.send(first, outputs=[item])
    c.update(study, receipt, c.send(other))
    for address in ({}, dict(to="nobody"), dict(ref=shared), dict(to=first.actor, ref=item)):
        assert "ERROR" in r.execute("message", message="what?", **address)
    assert "ERROR" in Research(other).execute("message", to=first.actor, message="what?")
    msg = dict(ref=item, message="revise", write_id="revision")
    reply = ask(study, **msg)
    assert reply["to"] == first.actor and reply["status"] == "dispatched"
    assert {item, receipt} <= set(study.tools.calls[-1]["constraints"]["sources"])
    current = c.launch(study, monkeypatch, tmp_path)
    current.store.record(
        current.actor,
        "candidate",
        "mine",
        {"changes": "y"},
        expected=1,
        issue=current.issue,
        sources=[f"delegation/{current.actor}@1"],
    )
    assert "ERROR" in r.execute("message", ref=item, message="new")
    assert ask(study, **msg) == reply
    assert ask(study, ref=receipt, message="anything else?")["to"] == first.actor
    assert len(study.tools.calls) == 3


def test_message_during_measurement_preserves_watch_until_feedback(
    first, study, monkeypatch, tmp_path
):
    s = study.rt.store
    item = c.authored(first, "candidate", "mine", {"changes": "x"})
    c.update(study, c.send(first, outputs=[item], watch=[item]))
    ask(study, ref=item, message="what did you expect?")
    during = c.outcome(s, "during", [item])
    c.update(study, during)
    assert len(study.tools.calls) == 2
    follow = c.launch(study, monkeypatch, tmp_path)
    c.update(study, c.send(follow))
    assert len(study.tools.calls) == 3
    assert {item, during} <= set(study.tools.calls[-1]["constraints"]["sources"])
    c.update(study, c.send(c.launch(study, monkeypatch, tmp_path)), c.outcome(s, "late", [item]))
    assert len(study.tools.calls) == 3


def test_message_does_not_broaden_layered_purposes(layered, monkeypatch, tmp_path):
    s = layered.rt.store
    c.update(layered, layer.profile(layered))
    child = c.launch(layered, monkeypatch, tmp_path)
    item = c.authored(child, "candidate", "mine", {"changes": "x"})
    c.update(layered, c.send(child, outputs=[item], watch=[item], watch_purposes=["training"]))
    ask(layered, ref=item, message="why?")
    follow = c.launch(layered, monkeypatch, tmp_path)
    attempt = s.record("main", "attempt", "small", dict(purpose="microbenchmark"), sources=[item])
    fail = s.record(
        "observer", "settled", "small", {"receipts": {"node": {"exit_code": 1}}}, sources=[attempt]
    )
    count = len(layered.tools.calls)
    c.update(layered, c.send(follow), fail)
    assert len(layered.tools.calls) == count
    c.update(layered, c.outcome(s, "real", [item]))
    assert len(layered.tools.calls) == count + 1
    assert fail not in layered.tools.calls[-1]["constraints"]["sources"]


def test_lock_then_close_survives_restart(first, study, monkeypatch, tmp_path):
    item = c.authored(first, "candidate", "mine", {"changes": "x"})
    c.update(study, c.send(first, outputs=[item], watch=[item]))
    with monkeypatch.context() as patch:
        patch.setattr("flagscale_agent.react.multi_agent.resume.session_busy", lambda *_: True)
        assert ask(study, ref=item, message="why?")["status"] == "queued"
        assert len(study.tools.calls) == 1
    study.deliver([], {}, False)
    follow = c.launch(study, monkeypatch, tmp_path)
    c.update(study, c.send(follow, watch=[item]))
    assert ask(study, "close", to=first.actor, message="no longer relevant")["status"] == "closed"
    c.outcome(study.rt.store, "late", [item])
    again = Workflow.bind(study.rt, study.tools, c.TASK)
    again.deliver([], {}, True)
    assert ask(again, "team")["researchers"][0]["status"] == "closed"
    assert "closed" in Research(study.rt).execute("message", ref=item, message="new")
    with pytest.raises(ValueError, match="closed"):
        again.investigate(investigation="latency", goal="new", sources=[item])
    assert len(study.tools.calls) == 2


def test_explicit_delivery_does_not_repeat_the_same_measurement(
    first, study, monkeypatch, tmp_path
):
    item = c.authored(first, "candidate", "mine", {"changes": "x"})
    c.update(study, c.send(first, outputs=[item], watch=[item]))
    measured = c.outcome(study.rt.store, "aligned", [item])
    ask(study, ref=item, sources=[measured], message="explain result")
    follow = c.launch(study, monkeypatch, tmp_path)
    assert measured in c.receive(follow)["sources"]
    c.update(study, c.send(follow), measured)
    study.deliver([], {}, True)
    assert len(study.tools.calls) == 2


def test_recover_claim_when_worker_failed_before_parent_ack(first, study):
    s = study.rt.store
    ticket = ask(study, to=first.actor, message="clarify")["ref"]
    c.send(first)
    key = ticket.split("/")[1].partition("@")[0]
    s.record(
        "runtime",
        "workflow",
        key,
        dict(s.lookup(ticket)["data"], status="dispatching"),
        expected=1,
        sources=[ticket],
    )
    tid = "abcdef012345"
    s.delegate(tid, dict(role="researcher", investigation=first.issue, sources=[ticket]), "clarify")
    s.record("runtime", "worker", tid, dict(status="FAILED"), sources=[f"delegation/{tid}@1"])
    again = Workflow.bind(study.rt, study.tools, c.TASK)
    again.deliver([], {}, True)
    assert s.history("workflow/" + key)[-1]["data"]["delegation"] == f"delegation/{tid}@1"
    [owner] = ask(again, "team")["researchers"]
    assert owner["status"] == "failed" and not owner.get("pending")
    assert ask(again, "close", to=first.actor, message="stop")["status"] == "closed"
    assert len(study.tools.calls) == 1


def test_trial_guard_uses_same_subscription_after_message_and_close(
    first, study, monkeypatch, tmp_path
):
    from flagscale_agent.react.training.loop_guards import _owner

    def watching(ref):
        return _owner({r["ref"]: r for r in study.rt.store.heads("main")}, {ref})

    item = c.authored(first, "candidate", "mine", {"changes": "x"})
    c.update(study, c.send(first, outputs=[item], watch=[item]))
    ask(study, ref=item, message="clarify")
    follow = c.launch(study, monkeypatch, tmp_path)
    alternate = c.authored(follow, "candidate", "micro", {"changes": "y"})
    c.update(
        study,
        c.send(follow, outputs=[alternate], watch=[alternate], watch_purposes=["microbenchmark"]),
    )
    assert watching(item) and not watching(alternate)
    ask(study, "close", to=first.actor, message="finished")
    assert not watching(item)


def test_prior_point_is_a_source_not_a_new_output_or_a_new_watch(
    first, study, monkeypatch, tmp_path
):
    old = c.authored(first, "point", "cat", {"observation": "copy"})
    c.update(study, c.send(first, outputs=[old]))
    ask(study, to=first.actor, message="how many launches?")
    second = c.launch(study, monkeypatch, tmp_path)
    newer = c.authored(second, "point", "pair", {"observation": "two kernels"})
    with pytest.raises(ValueError, match="watch requires"):
        c.protocol.validate(second.store, second.actor, c.packet(outputs=[old], watch=[old]))
    receipt = c.send(second, outputs=[old, newer])
    packet = study.rt.store.lookup(receipt)["data"]["handoff"]
    assert packet["outputs"] == [newer] and packet["prior_outputs"] == [old] and not packet["watch"]
    card = c.focus.card(study.rt.store, receipt)
    assert old in card["sources"] and card["contributions"] == [newer]
    c.update(study, receipt)
    third = c.launch(
        study, monkeypatch, tmp_path, investigation="different", goal="alternate", sources=[old]
    )
    with pytest.raises(ValueError, match="original author"):
        c.protocol.validate(third.store, third.actor, c.packet(outputs=[old]))
    forged = dict(c.packet(), prior_outputs=[old])
    with pytest.raises(ValueError, match="original author"):
        c.protocol.validate(third.store, third.actor, forged, current=False)
