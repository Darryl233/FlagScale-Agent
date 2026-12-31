"""Declared device sets, independent of run labels, endpoint names and logged peak coverage."""

import hashlib
import json
from types import SimpleNamespace

from .test_native import call as call
from .test_parallel_groups import group, run
from .test_runtime import rt as rt
from flagscale_agent.react.tools import ToolRegistry
from flagscale_agent.react.training.profile import training_tools
from flagscale_agent.react.training.research_guard import ResearchGuard
from flagscale_agent.react.training.runtime import TrainingRuntime
from flagscale_agent.react.training.store import records


def test_declared_set_matches_for_worker_coordinator_and_guard(rt, call, monkeypatch):
    lease = group("west")
    base = run(call, "A", lease, 8)
    reverse = dict(lease, devices=list(reversed(lease["devices"])))
    same = run(call, "B", reverse, 7)
    grant = group("east")
    contract = SimpleNamespace(
        id="lab",
        goal="measure",
        constraints=dict(role="experiment", investigation="x", submit=grant),
    )
    for key, value in rt.child_env(contract).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("FLAGSCALE_TASK_ID", contract.id)
    ledger = SimpleNamespace(get=lambda _: SimpleNamespace(contract=contract))
    worker = TrainingRuntime(rt.store.root / "lab", ledger=ledger)
    api = training_tools(ToolRegistry(), worker)
    receipts = {}

    def delegated(tool, action, **kwargs):
        if action in {"acquire", "release"}:
            return call(tool, action, **kwargs)
        raw = api.execute(tool, action=action, **kwargs)
        assert not raw.startswith("ERROR"), raw
        receipts[action] = json.loads(raw)
        return receipts[action]

    other = run(delegated, "A-again", grant, 6, base)
    east = receipts["submit"]["device_group"]
    west = call("measure", "verify", observed=base)["device_group"]
    assert east == receipts["training"]["device_group"] != west
    assert (
        west == hashlib.sha256(records.encode(sorted(lease["devices"])).encode()).hexdigest()[:24]
    )
    opts = dict(reference=base, window=[1, 2], atol=0, rtol=0)
    checked = delegated("measure", "verify", observed=other, **opts)
    assert checked["device_group"] == east and checked["status"] == "checked"
    cross = checked["common_window"]
    assert cross["observed_device_group"] == east and cross["reference_device_group"] == west
    assert cross["same_declared_devices"] is False and cross["diagnostic_only"]
    assert "跨组" in cross["device_note"]
    within = call("measure", "verify", observed=same, **opts)["common_window"]
    assert within["same_declared_devices"] is True and "同组" in within["device_note"]
    assert within["observed_device_group"] == within["reference_device_group"] == west

    # Legacy data can replay numerically without binding the submission in its links.
    detached = rt.store.record("main", "measurement", "detached", rt.store.lookup(base)["data"])
    missing = call("measure", "verify", observed=other, **dict(opts, reference=detached))
    assert missing["common_window"]["reference_device_group"] is None
    assert missing["common_window"]["same_declared_devices"] is None
    assert "未知" in missing["common_window"]["device_note"]
    assert call("measure", "verify", observed=detached)["device_group"] is None

    guard = ResearchGuard(rt, None, lambda: "")
    facts = guard.packet(rt.store.heads("main"), "finish")["evidence"]
    for ref, run_id, key in ((base, "A", west), (same, "B", west), (other, "A-again", east)):
        for target in (ref, f"attempt/{run_id}@1"):
            assert facts[target]["observed"]["device_group"] == key
            assert "device_group" not in rt.store.lookup(target)["data"]
    assert not any(d in str(facts) for d in lease["devices"] + grant["devices"])


def test_missing_or_unbound_devices_are_unknown_in_review(rt):
    s = rt.store
    a = s.record("main", "attempt", "A", dict(devices=["d"]))
    b = s.record("main", "attempt", "B", dict(devices=["e"]))
    wrong = s.record("main", "measurement", "same-as-A", dict(attempt="A"), sources=[b])
    missing = s.record("main", "measurement", "A", dict(attempt="A"))
    stale = s.record("main", "measurement", "old", dict(attempt="A"), sources=[a])
    s.record("main", "attempt", "A", dict(devices=["d"]), expected=1)
    refs = [wrong, missing, stale]
    for i, devices in enumerate((None, [], [" "], [1], ["d", "d"])):
        name = f"invalid-{i}"
        attempt = s.record("main", "attempt", name, dict(devices=devices))
        measured = s.record("main", "measurement", name, dict(attempt=name), sources=[attempt])
        refs.extend((attempt, measured))
    guard = ResearchGuard(rt, None, lambda: "")
    facts = guard.packet(s.heads("main"), "finish", focus=refs)["evidence"]
    for ref in refs:
        assert facts[ref]["observed"].get("device_group") is None
