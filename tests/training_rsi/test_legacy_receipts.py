"""Exercise upgrades against temporary receipts without a network, model or device."""

import hashlib
import json
from pathlib import Path

import pytest

from .test_native import SETTINGS, call as call, log
from .test_runtime import rt as rt
from flagscale_agent.react.training import diagnostics, reporting
from flagscale_agent.react.training.measurements import Replay, analyze
from flagscale_agent.react.training.receipts import read_receipt
from flagscale_agent.react.training.runtime import preview


def seed(
    rt,
    name,
    *,
    manual=True,
    include_log=False,
    dropped=False,
    custom=False,
    group=None,
    success=False,
):
    s = rt.store
    p = s.root / "search" / "runs" / name / "a" / "exit.json"
    p.parent.mkdir(parents=True)
    row = dict(
        attempt=name,
        endpoint="a",
        terminal=True,
        exit_code=1,
        host="worker",
        submitted_ns=1_000_000_000,
        finished_ns=3601_000_000_000,
        argv_sha256=hashlib.sha256(b"test").hexdigest(),
    )
    if manual:
        row.update(receipt_provenance="main-written from control log", start_failed=True)
    if dropped:
        row.update(child_spawned=False)
    if success or include_log:
        body = log().encode() if success else b""
        p.with_name("output.log").write_bytes(body)
        row.update(output_sha256=hashlib.sha256(body).hexdigest())
    if success:
        row.pop("start_failed", None)
        row.update(exit_code=0)
    elif not manual:
        row.update(
            exit_code=125,
            start_failed=True,
            child_spawned=False,
            failure_stage="receipt_directory",
            errno=2,
        )
    p.write_text(json.dumps(row))
    entry = read_receipt(s.root, p, name, "a")
    if dropped:
        entry.pop("child_spawned")
    group = group or name
    attempt = dict(endpoints=["a"], devices=["d"] if success else [group + "0", group + "1"])
    if not custom:
        attempt.update(jobs={"a": {"argv": ["test"], "expected_host": "worker"}})
    ref = s.record("main", "attempt", name, attempt)
    s.record(
        "observer" if not custom else "main",
        "settled",
        name,
        dict(receipts={"a": entry}),
        sources=[ref],
    )
    return p


@pytest.mark.parametrize("dropped,include_log", [(False, False), (True, False), (False, True)])
def test_legacy_observer_metadata_stays_unverified(call, rt, dropped, include_log):
    path = seed(rt, "old", dropped=dropped, include_log=include_log)
    seed(rt, "real", manual=False, include_log=True)
    baseline = path.read_bytes()
    status = call("experiment", "status", id="old")
    assert "a" in status["unverified_endpoints"] and "verified" not in status
    call("experiment", "diagnose", id="old", error="unverified")
    call("measure", "training", experiment="old", error="unverified", **SETTINGS)
    timers = call("measure", "timers", experiment="old")
    assert not timers["all_logs_verified"] and "a" in timers["unverified_endpoints"]
    observed = diagnostics.endpoint_progress(
        rt.store, "old", rt.store.lookup("attempt/old@1")["data"]
    )
    assert "a" in observed["invalid_receipts"] and not observed["verified_endpoints"]
    report = reporting.publish(rt, strict=True)
    data = json.loads(Path("delivery/measurements.json").read_text())
    runs = {item["id"]: item for item in data["runs"]}
    groups = {item["attempts"][0]: item for item in data["device_groups"]}
    assert "未核实" in runs["old"]["status"] and "不计" in report["markdown"]
    assert runs["old"]["recorded_exits"] == {"a": 1}
    assert not runs["old"]["exits"] and not runs["old"]["endpoint_receipt_times"]
    assert "a" in runs["old"]["unverified_endpoints"]
    assert groups["old"]["device_hours"] is None and data["device_hours"] is None
    assert groups["old"]["known_device_hours"] is None
    assert data["known_device_hours"] == groups["real"]["known_device_hours"] == 2.0
    assert groups["real"]["device_hours"] == 2.0 and runs["real"]["exits"] == {"a": 125}
    assert call("experiment", "diagnose", id="real")["verified"]
    assert path.read_bytes() == baseline
    assert (
        call("research", "get", ref="settled/old", ledger_only=True)["data"]["receipts"]["a"][
            "exit_code"
        ]
        == 1
    )
    if not include_log:
        event = preview(rt.store.lookup("settled/old@1"))[-1]
        assert "a" in event["unverified_endpoints"]
        assert "read_only_query" not in event


def test_custom_backend_keeps_its_own_receipt_contract(rt):
    seed(rt, "custom", custom=True)
    run = reporting.snapshot(rt, Replay(rt.store), strict=True)
    assert run["runs"][0]["exits"] == {"a": 1} and run["device_hours"] == 2.0


@pytest.mark.parametrize("manual", [True, False])
def test_modified_receipt_is_not_a_legacy_exception(rt, manual):
    p = seed(rt, "record", manual=manual, include_log=True)
    p.write_text(json.dumps(dict(json.loads(p.read_text()), receipt_provenance="changed")))
    with pytest.raises(ValueError, match="receipt changed"):
        reporting.snapshot(rt, Replay(rt.store), strict=True)


def test_partial_usage_across_two_groups_and_old_renderer_inputs(rt):
    for group in ("a", "b"):
        seed(rt, "old-" + group, group=group)
        seed(rt, "real-" + group, manual=False, include_log=True, group=group)
    data = reporting.snapshot(rt, Replay(rt.store), strict=True)
    assert data["device_hours"] is None and data["known_device_hours"] == 4
    assert set(data["incomplete"]) == {"old-a", "old-b"}
    text = reporting.renderer.render(data)
    assert "小计 4 设备小时" in text and "总量未知" in text
    assert text.count("已知小计 2 设备小时") == 2
    for row in [data, *data["device_groups"]]:
        assert row["device_hours"] is None
        row.pop("known_device_hours")
    assert "小计" not in reporting.renderer.render(data)


def test_historical_success_cannot_validate_or_serve_as_numerical_control(call, rt):
    # Match the original parser and every hash. Only the receipt source is suspect.
    old = seed(rt, "old", success=True)
    new = seed(rt, "trial", success=True, manual=False)
    base, rows = analyze({"a": old.with_name("output.log")}, SETTINGS, ["d"])
    base.update(attempt="old", settled="settled/old@1")
    ref = rt.store.record(
        "main", "measurement", "old", base, sources=["attempt/old@1", base["settled"]]
    )
    settings = dict(SETTINGS, reference=ref, atol=0.001, rtol=0.001)
    trial, _ = analyze({"a": new.with_name("output.log")}, settings, ["d"], (base, rows))
    trial.update(attempt="trial", settled="settled/trial@1")
    derived = rt.store.record(
        "main", "measurement", "trial", trial, sources=["attempt/trial@1", trial["settled"], ref]
    )
    assert trial["workload_complete"] and not trial["failed_steps"]
    assert call("experiment", "diagnose", id="trial")["verified"]
    for observed in (ref, derived):
        call("measure", "verify", observed=observed, error="old: unverified native")
    call(
        "measure",
        "training",
        experiment="trial",
        id="another",
        **settings,
        error="old: unverified native",
    )
    call("report", "generate", error="old: unverified native")
    with pytest.raises(ValueError, match="old: unverified native"):
        reporting.publish(rt, strict=True)
    assert not rt.store.history("measurement/another")
    assert not rt.store.history("report/measurements")
    assert not (rt.store.root / "delivery" / "measurements.json").exists()


@pytest.mark.parametrize("explicit_null", [True, False])
def test_preview_flags_missing_native_start_without_judging_custom_receipts(explicit_null):
    entry = dict(
        exit_code=1,
        path="search/runs/job/a/exit.json",
        output_sha256="output",
        argv_sha256="argv",
        finished_ns=10,
    )
    if explicit_null:
        entry["submitted_ns"] = None
    row = dict(
        ref="settled/job@1",
        author="observer",
        data={"receipts": {"a": entry, "b": dict(entry, submitted_ns=0)}},
    )
    info = preview(row)[-1]
    assert info["endpoint_exit_codes"] == {"a": 1, "b": 1}
    assert set(info["unverified_endpoints"]) == {"a"}
    note = info["unverified_endpoints"]["a"]
    assert "submitted_ns" in note and "未核实" in note and "回读" in note
    assert "unverified_endpoints" not in preview(dict(row, author="main"))[-1]
    entry["submitted_ns"] = 1
    assert "unverified_endpoints" not in preview(row)[-1]
