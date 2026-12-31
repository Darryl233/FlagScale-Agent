"""Group identity follows leased devices even when both sets use endpoints a and b."""

import json
import sys
from pathlib import Path

import pytest

from .test_native import SETTINGS, call as call, log
from .test_runtime import rt as rt


def group(owner):
    return dict(owner=owner, devices=[f"{owner}-{i:02}" for i in range(16)])


def run(call, name, lease, ms, reference=None):
    call("experiment", "acquire", **lease)
    text = log(ms=ms).replace('"device": "d"', f'"device": "{lease["devices"][0]}"')
    side = 'TRAINING_RSI {"kind":"implementation","digest":"module"}'
    jobs = {
        "a": {"argv": [sys.executable, "-c", f"print({text!r})"]},
        "b": {"argv": [sys.executable, "-c", f"print({side!r})"]},
    }
    call("experiment", "submit", id=name, jobs=jobs, **lease)
    end = call("experiment", "wait", id=name, seconds=12, until_settled=True)
    assert end["settled"]["receipts"].keys() == jobs.keys()
    control = dict(reference=reference, atol=0.001, rtol=0.001) if reference else {}
    m = call("measure", "training", experiment=name, **SETTINGS, **control)
    assert m["workload_complete"] and not m["failed_steps"]
    call("experiment", "release", **lease)
    return m["ref"]


@pytest.fixture
def measurements(call):
    ref = run(call, "reference", group("west"), 7)
    a = run(call, "base", group("east"), 8, ref)
    b = run(call, "trial", group("east"), 6, ref)
    return ref, a, b


def test_distinguish_numerical_control_from_performance_groups(call, measurements):
    ref, a, b = measurements
    assert call("measure", "verify", observed=b)["status"] == "checked"
    call("measure", "pairs", groups=[[[ref, "A"], [b, "B"]]], id="mixed", error="devices")
    cross = call("research", "compare", observed=b, reference=ref)
    assert float(cross["delta"]["lhs_minus_rhs"]) == -1
    assert cross["diagnostic_only"] and cross["warnings"]
    assert not cross["device_scope"]["same_declared_devices"]
    valid = call("research", "compare", observed=b, reference=a)
    assert float(valid["delta"]["lhs_minus_rhs"]) == -2
    assert valid["device_scope"]["same_declared_devices"]
    assert not valid["device_scope"]["control_matches_devices"]
    assert not valid.get("diagnostic_only")
    assert any("数值参考来自不同" in message for message in valid["warnings"])
    separate = call("measure", "training", experiment="base", id="independent", **SETTINGS)["ref"]
    call("research", "compare", observed=b, reference=separate, error="matching controls")


def test_paired_reports_show_which_group_provided_the_numerical_reference(call, measurements):
    ref, a, b = measurements
    pair = call("measure", "pairs", groups=[[[a, "A"], [b, "B"]]], id="same")
    assert pair["step_reduction_percent"] == 25
    assert any("数值参考来自不同" in message for message in pair["warnings"])
    scope = pair["device_scope"]
    assert scope["same_declared_devices"] and not scope["control_matches_devices"]
    assert scope["numerical_control"] == ref
    assert scope["control_attempt"] == "attempt/reference@1"
    assert scope["performance_attempts"] == ["attempt/base@1", "attempt/trial@1"]
    report = call("report", "generate")
    assert "数值参考来自不同" in report["markdown"]
    snapshot = json.loads(Path("delivery/measurements.json").read_text())
    assert snapshot["comparisons"][0]["device_scope"] == scope
    assert len(snapshot["device_groups"]) == 2
    assert snapshot["device_hours"] == pytest.approx(
        sum(g["device_hours"] for g in snapshot["device_groups"])
    )


def test_pending_group_does_not_mask_settled_group_cost(call, rt):
    run(call, "ready", group("east"), 8)
    rt.store.record("main", "attempt", "pending", dict(endpoints=["a", "b"], **group("west")))
    report = call("report", "generate")
    snapshot = json.loads(Path("delivery/measurements.json").read_text())
    runs = {item["id"]: item for item in snapshot["runs"]}
    assert snapshot["device_hours"] is None
    groups = {g["attempts"][0]: g for g in snapshot["device_groups"]}
    assert groups["ready"]["devices"] == group("east")["devices"]
    assert runs["ready"]["owner"] == "east"
    assert not runs["pending"]["endpoint_receipt_times"]
    stamps = runs["ready"]["endpoint_receipt_times"]
    for node in ("a", "b"):
        receipt = json.loads(Path(f"search/runs/ready/{node}/exit.json").read_text())
        assert stamps[node] == {k: receipt[k] for k in ("host", "submitted_ns", "finished_ns")}
    assert "不能证明训练计算重叠" in report["markdown"]
    assert groups["ready"]["device_hours"] > 0
    assert groups["pending"]["device_hours"] is None
    assert groups["pending"]["devices"] == group("west")["devices"]
    assert "设备组" in report["markdown"]
    assert "east-00" not in report["markdown"].split("按各端起止时间估算")[-1]
    call("research", "finish", outcome="complete", summary="test", error="unsettled")
