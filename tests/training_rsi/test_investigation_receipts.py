"""Coordinator receipts expose actual ledger routing, not inferred research links."""

import json
import sqlite3
from types import SimpleNamespace

from .test_native import SETTINGS, call as call, launch, log
from .test_runtime import rt as rt
from flagscale_agent.react.training.runtime import TrainingRuntime
from flagscale_agent.react.training.tools import Research


def question(call, name="setup"):
    return call("research", "question", id=name, data={"question": "What changed?"})["ref"]


def evidence(call, name, **kwargs):
    return call("research", "record", kind="evidence", id=name, data={}, **kwargs)


def test_main_only_experiment_and_measurement_can_be_shared_without_resubmitting(call, rt):
    q = question(call)
    intent = launch(call, "unbound", log(), question="What changed?")
    measurement = call("measure", "training", experiment="unbound", **SETTINGS)
    note = evidence(call, "initial")
    for receipt in (intent, measurement, note):
        assert receipt["routed_investigations"] == []
        assert receipt["available_investigations"] == ["setup"]
        assert "sources" in receipt["routing_hint"] and "investigation" in receipt["routing_hint"]
    assert intent["linked_sources"] == note["linked_sources"] == []
    assert measurement["linked_sources"] == [intent["attempt"], "settled/unbound@1"]
    assert intent["status"] == "intent" and intent["remote_status"] == "unknown"
    refs = [intent["attempt"], measurement["ref"], note["ref"]]
    assert not set(refs).intersection(row["ref"] for row in rt.store.heads("setup"))
    # A new note explicitly links the originals. Their stored versions stay untouched.
    link = evidence(call, "share", investigation="setup", sources=[q, *refs])
    assert link["routed_investigations"] == ["setup"]
    assert link["linked_sources"] == [q, *refs]
    assert "routing_hint" not in link
    assert set(refs).issubset(row["ref"] for row in rt.store.heads("setup"))
    assert rt.store.lookup(intent["attempt"])["links"] == {}


def test_inherited_multiple_routes_preserve_exact_versions_and_typed_sources(call):
    first, second = question(call, "a"), question(call, "b")
    call("research", "question", id="a", expected=1, data={"status": "revised"})
    point = call(
        "research", "point", id="point", data={"title": "check", "evidence": [second, first]}
    )
    assert point["linked_sources"] == [second, first]
    assert point["routed_investigations"] == ["a", "b"]
    candidate = call(
        "research",
        "candidate",
        id="trial",
        data={"title": "probe", "changes": "code"},
        sources=[point["ref"]],
    )
    intent = launch(call, "trial", log(), candidate=candidate["ref"])
    assert intent["linked_sources"] == [candidate["ref"]]
    assert intent["routed_investigations"] == ["a", "b"]
    assert "routing_hint" not in intent and "available_investigations" not in intent


def test_explicit_routing_does_not_invent_a_source_or_worker_ack(call, rt):
    question(call)
    intent = launch(call, "specified", log(), investigation="setup")
    assert intent["routed_investigations"] == ["setup"]
    assert intent["linked_sources"] == []
    assert "sources" in intent["routing_hint"]
    assert rt.store.delivery(intent["attempt"], "setup") == {"setup": []}


def test_no_extra_routing_fields_without_investigations_or_for_workers(call, rt, monkeypatch):
    standalone = evidence(call, "independent")
    assert not any("routing" in key or "investigations" in key for key in standalone)
    question(call, "other-investigation")
    contract = SimpleNamespace(
        id="worker", goal="inspect", constraints={"role": "attribution", "investigation": "local"}
    )
    for key, value in rt.child_env(contract).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("FLAGSCALE_TASK_ID", contract.id)
    worker = TrainingRuntime(rt.store.root / contract.id)
    result = json.loads(Research(worker).execute("record", kind="evidence", id="child", data={}))
    assert "other-investigation" not in str(result) and "routed_investigations" not in result
    assert rt.store.lookup(result["ref"])["links"]["input"] == ["delegation/worker@1"]


def test_only_suggestions_are_abbreviated_and_unrelated_sources_are_not_a_route(call):
    original = evidence(call, "before")["ref"]
    questions = [question(call, label) for label in "dcba"]
    unlinked = evidence(call, "elsewhere", sources=[original])
    assert unlinked["routed_investigations"] == []
    assert unlinked["linked_sources"] == [original]
    assert unlinked["available_investigations"] == ["a", "b", "c"]
    assert unlinked["more_investigations"] == 1
    linked = evidence(call, "all", sources=questions)
    assert linked["routed_investigations"] == ["a", "b", "c", "d"]
    assert linked["linked_sources"] == questions and "routing_hint" not in linked


def test_projection_failure_does_not_invalidate_already_committed_result(rt, monkeypatch):
    ref = rt.store.record("main", "evidence", "saved", {})
    receipt = {"ref": ref, "warnings": ["prior"]}

    def fail():
        raise sqlite3.OperationalError("unavailable")

    monkeypatch.setattr(rt.store, "connection", fail)
    result = rt.store.with_routing(receipt, ref)
    assert result["ref"] == ref and result["warnings"] == ["prior"]
    assert result["routing_error"] and "routed_investigations" not in result
