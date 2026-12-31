"""Grouped controls work from independent measurements without changing their history."""

import json
from pathlib import Path

import pytest

from .test_native import CONTROL, LEASE, SETTINGS, call as call, launch, log
from .test_runtime import rt as rt
from flagscale_agent.react.training.store import objects


def _registered(call, name, *, control=None, **kwargs):
    launch(call, name, log(**kwargs))
    call("experiment", "release", **LEASE)
    return call("measure", "training", experiment=name, **SETTINGS, **(control or {}))["ref"]


def test_single_common_check_retains_originals_and_order(call, rt):
    base = _registered(call, "base")
    b1 = _registered(call, "b1", ms=7, loss=1.001, implementation="B")
    b2 = _registered(call, "b2", ms=6, implementation="B", control=CONTROL)
    repeat = _registered(call, "repeat")
    groups = [[[base, "A"], [b1, "B"]], [[b2, "B"], [repeat, "A"]]]
    args = dict(id="test", groups=groups)
    call("measure", "pairs", error="different numerical controls", **args)
    call("measure", "pairs", error="rtol", reference=base, atol=0.001, **args)
    call("measure", "pairs", error="tolerance differs", **args, **dict(CONTROL, rtol=0.2))
    result = call("measure", "pairs", **args, **CONTROL)
    assert result["order_check"]["status"] == "both_orders"
    assert set(result["control_checks"]) == {b1, b2, repeat}
    check = result["control_checks"][b1]
    assert check["compared_steps"] == 2 and check["worst_steps"] == [2]
    assert check["max_error"] == pytest.approx(0.001)
    assert rt.store.lookup(b1)["data"]["status"] == "reference"
    report = call("report", "generate")
    assert "本次配对共同数值参考" in report["markdown"]
    snapshot = json.loads(Path("delivery/measurements.json").read_text())
    assert snapshot["comparisons"][0]["control_checks"] == result["control_checks"]


def test_extra_control_invalidates_comparison_and_never_waives_failed_step(call, rt):
    base = _registered(call, "base")
    a = _registered(call, "a")
    b = _registered(call, "b", ms=6, loss=1.1)
    args = dict(id="trial", groups=[[[a, "A"], [b, "B"]]], **CONTROL)
    call("measure", "pairs", error="failed validation", **args)
    assert not rt.store.history("comparison/trial")
    c = _registered(call, "c", ms=7)
    args["groups"][0][1][0] = c
    check = call("measure", "pairs", diagnostic_only=True, **args)
    assert set(check["control_checks"]) == {a, c}
    assert not rt.store.history("comparison/trial")
    ref = call("measure", "pairs", **args)["ref"]
    assert base in rt.store.lookup(ref)["links"]["input"]
    links = objects.measurement_links(rt.store.heads("main"), [a, c, ref])
    assert links["registrations"][ref]["same_measurement_set"]
    call("measure", "training", experiment="base", expected=1, **SETTINGS)
    links = objects.measurement_links(rt.store.heads("main"), [a, c, ref])
    assert not links["registrations"]
    call("report", "generate")
    snapshot = json.loads(Path("delivery/measurements.json").read_text())
    assert snapshot["comparisons"] == []


def test_workflow_diagnostic_order_recomputed_on_publish_and_not_promoted(call, rt):
    from types import SimpleNamespace

    base = _registered(call, "base")
    first = _registered(call, "b1", ms=7, implementation="B")
    repeat = _registered(call, "repeat")
    second = _registered(call, "b2", ms=7, implementation="B")
    args = dict(groups=[[[base, "A"], [first, "B"]], [[repeat, "A"], [second, "B"]]], **CONTROL)
    rt.workflow = SimpleNamespace(pair_requests={})
    for _ in range(2):
        response = call("measure", "pairs", diagnostic_only=True, **args)
        assert response["order_check"] == dict(orders=["AB", "AB"], status="single_order")
    assert len(rt.workflow.pair_requests) == 1
    assert not rt.store.history("report/measurements")
    for _ in range(2):
        report = call("report", "generate")
        assert "AB、AB" in report["markdown"] and "只含一个方向" in report["markdown"]
        snapshot = json.loads(Path("delivery/measurements.json").read_text())
        assert not snapshot["comparisons"]
        [diagnostic] = snapshot["diagnostic_pairs"]
        assert (
            diagnostic["diagnostic_only"] and diagnostic["order_check"] == response["order_check"]
        )
        rt.workflow.pair_requests.clear()
    call("measure", "pairs", id="official", **args)
    call("report", "generate")
    snapshot = json.loads(Path("delivery/measurements.json").read_text())
    assert len(snapshot["comparisons"]) == 1 and not snapshot.get("diagnostic_pairs")


def test_peak_summary_preserves_raw_values_and_missing_mfu(call):
    raw = log().replace('"step_ms":', '"tflops_per_gpu": 60, "step_ms":')
    launch(call, "basis", raw)
    first = call("measure", "training", experiment="basis", **SETTINGS)
    assert "peak" in first["mfu_note"]
    second = call("measure", "training", experiment="basis", id="explicit", peak=300, **SETTINGS)
    assert "mfu_note" not in second
    report = call("report", "generate")
    text = report["markdown"]
    assert "allocator（1 卡）220–220" in text and "逐卡显存峰值见 measurements.json" in text
    assert "60 | — | —" in text and "60 | 300 | 20" in text
    data = json.loads(Path("delivery/measurements.json").read_text())["measurements"]
    assert data[first["ref"]]["evidence"]["peak_bytes"] == {"allocator": {"d": 220}}
    assert "mfu_percent" not in data[first["ref"]]["performance"]
    assert data[second["ref"]]["performance"]["mfu_percent"] == 20


def test_cited_pair_order_surfaces_on_edit_and_pause_without_blocking(call, rt):
    from flagscale_agent.react.guard import GuardContext
    from flagscale_agent.react.training.reporting import cited_order_note, finish
    from flagscale_agent.react.training.routing import TrainingRoute

    base = _registered(call, "base")
    variant = _registered(call, "variant", ms=7, implementation="B", control=CONTROL)
    pair = call("measure", "pairs", id="round2", groups=[[[base, "A"], [variant, "B"]]], **CONTROL)
    ref = pair["ref"]
    claim = f"交付记录 `{ref}`（BA 顺序）"
    note = cited_order_note(rt, claim)
    assert f"{ref} AB" in note and f"{ref} BA" not in note
    assert not cited_order_note(rt, ref)
    assert not cited_order_note(rt, "BA 见 comparison/round2@99")
    assert not cited_order_note(rt, "BA 未复跑")
    for name, field in (
        ("shell", "command"),
        ("write_file", "content"),
        ("edit_file", "new_string"),
    ):
        after = TrainingRoute(rt).check_post(GuardContext(tool_name=name, tool_args={field: claim}))
        assert after.action == "inject" and note in after.message
    assert finish(rt, "paused", claim).endswith(note)
    assert finish(rt, "paused", "pause") == "pause"
