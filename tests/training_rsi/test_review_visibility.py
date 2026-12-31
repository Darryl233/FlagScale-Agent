"""Coordinator decision reviews remain private even if their ledger IDs are known."""

import json
from types import SimpleNamespace

import pytest

from .test_runtime import rt as rt
from flagscale_agent.react.training.runtime import TrainingRuntime
from flagscale_agent.react.training.tools import Research


@pytest.fixture
def worker(rt, monkeypatch):
    source = rt.store.record("main", "evidence", "shared", {"summary": "shared"})
    contract = SimpleNamespace(
        id="helper", goal="verify", constraints={"role": "attribution", "sources": [source]}
    )
    for key, value in rt.child_env(contract).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("FLAGSCALE_TASK_ID", contract.id)
    worker = TrainingRuntime(rt.store.root / contract.id)
    # A link to a subscribed topic routes even legacy review rows to this worker's mailbox.
    old = rt.store.record(
        "runtime", "decision_review", "d", {"challenge": "private-first"}, sources=[source]
    )
    rt.store.record("runtime", "decision_review", "d", {"response": "private-last"}, expected=1)
    rt.store.record("main", "review", "public", {"summary": "can read"}, sources=[source, old])
    return worker


def test_direct_and_historical_reads(rt, worker):
    main, sub = Research(rt), Research(worker)
    for ref in ("decision_review/d", "decision_review/d@1", "decision_review/d@2"):
        for action, options in (
            ("get", {}),
            ("get", {"raw": True}),
            ("read", {"ledger_only": True}),
            ("history", {}),
            ("related", {"upstream": True}),
        ):
            reply = sub.execute(action, ref=ref, **options)
            assert reply.startswith("ERROR") and "private-" not in reply, (action, ref, reply)
        expected = "private-first" if ref.endswith("@1") else "private-last"
        assert expected in main.execute("read", ref=ref)
    assert len(json.loads(main.execute("history", ref=ref))) == 2
    # An ordinary shared record need not be subscribed to in order to read it by ID.
    other = rt.store.record("main", "decision", "unrelated", {"summary": "also shared"})
    assert "also shared" in sub.execute("get", ref=other)
    assert "can read" in sub.execute("history", ref="review/public")


def test_worker_views_and_shared_links(rt, worker):
    shared, public = "evidence/shared@1", "review/public@1"
    with rt.store.connection() as db:
        assert db.execute(
            "SELECT count(*) FROM tr_mail WHERE issue=? AND ref LIKE 'decision_review/%'",
            (worker.issue,),
        ).fetchone() == (2,)
    for rows in (
        worker.pending(),
        worker.store.heads(worker.issue),
        worker.store.delivery_index(worker.issue, worker.actor),
    ):
        assert public in str(rows)
        assert "decision_review/" not in str(rows) and "private-" not in str(rows)
    for action, options in (
        ("get", {"ref": public}),
        ("history", {"ref": public}),
        ("related", {"ref": public, "upstream": True}),
        ("related", {"ref": shared}),
        ("decisions", {}),
        ("board", {}),
        ("status", {}),
        ("handoff", {}),
    ):
        reply = Research(worker).execute(action, **options)
        assert not reply.startswith("ERROR"), reply
        assert "decision_review/" not in reply and "private-" not in reply, (action, reply)
    worker_users = json.loads(Research(worker).execute("related", ref=shared))["used_by"]
    assert public in worker_users
    assert "decision_review/d@1" in rt.store.related(shared)["used_by"]
    assert rt.store.describe(public)["links"]["input"] == [shared, "decision_review/d@1"]


def test_review_revisions_do_not_wake_worker(rt, worker):
    history = []
    worker.acknowledge(worker.deliver(history))
    assert "decision_review/" not in str(history)
    revision = rt.store.record(
        "runtime", "decision_review", "d", {"response": "private"}, expected=2
    )
    assert worker.wait(0) == {"timeout": True}
    assert revision in rt.wait(0)["changed"]
    updated = rt.store.record("main", "review", "public", {"summary": "new"}, expected=1)
    assert worker.wait(0) == {"changed": [updated]}
