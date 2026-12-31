"""Read-only arithmetic over exact measurement and submission links."""

import pytest

from .test_native import call as call
from .test_runtime import rt as rt
from flagscale_agent.react.training.tools import evidence_links


def step(attempt, value):
    return dict(
        attempt=attempt,
        metric="step",
        unit="ms",
        window=[2, 6],
        value=value,
        settings=dict(total=6, window=[2, 6]),
        performance=dict(first=2, last=6, count=5, mean_step_ms=value),
        workload_complete=False,
        failed_steps=[],
    )


@pytest.fixture
def timing_refs(rt):
    s = rt.store
    # Neither lexical order, measurement creation order nor citation order is chronology.
    first = s.record("main", "attempt", "z", dict(devices=["d", "e"]))
    second = s.record("main", "attempt", "a", dict(devices=["e", "d"]))
    late = s.record("main", "measurement", "a", step("a", 10109.26), sources=[second])
    early = s.record("main", "measurement", "z", step("z", 11703.74), sources=[first])
    return [late, early]


def test_arithmetic_is_not_a_claim_or_an_edit(rt, call, timing_refs):
    late, early = timing_refs
    data = {"summary": "Earlier notes said 1563 ms."}
    note = call("research", "record", kind="evidence", id="test", data=data, sources=timing_refs)
    links = note["measurement_links"]
    facts = links["timing_arithmetic"]
    assert facts["earlier"] == early and facts["later"] == late
    assert facts["later_minus_earlier_ms"] == -1594.48
    assert facts["later_over_earlier"] == pytest.approx(10109.26 / 11703.74)
    assert facts["window"] == [2, 6] and facts["device_group"] and "账本" in facts["scope"]
    assert links["ledger_only"] and not links["registrations"]
    assert all(r["workload_complete"] is False for r in links["submissions"])
    before = rt.store.heads("main")
    read = call("research", "get", ref=note["ref"])
    assert read["measurement_links"] == links and read["data"] == data
    assert rt.store.heads("main") == before
    rt.store.record(
        "main", "measurement", "z", step("z", 9500), expected=1, sources=["attempt/z@1"]
    )
    stale = call("research", "get", ref=note["ref"])["measurement_links"]
    assert early in stale["unavailable_or_stale"] and "timing_arithmetic" not in stale


@pytest.mark.parametrize(
    "case",
    [
        "unbound",
        "different_attempt",
        "extra_attempt",
        "same_attempt",
        "same_revision",
        "partial",
        "cross",
        "duplicate",
        "metric",
        "unit",
        "zero",
        "boolean",
        "window",
        "empty",
        "reversed",
        "boolean_window",
        "out_of_scope",
        "conflict",
        "extra_measurement",
    ],
)
def test_ambiguous_arithmetic_is_omitted(rt, timing_refs, monkeypatch, case):
    rows = rt.store.heads("main")
    index = {r["ref"]: r for r in rows}
    later = index[timing_refs[0]]
    data = later["data"]
    attempt = index["attempt/a@1"]
    if case == "unbound":
        later["inputs"] = {}
    elif case in ("different_attempt", "same_attempt"):
        later["inputs"] = dict(input=["attempt/z@1"])
        if case == "same_attempt":
            data["attempt"] = "z"
    elif case == "extra_attempt":
        later["inputs"]["input"].append("attempt/z@1")
    elif case == "same_revision":
        attempt["revision"] = index["attempt/z@1"]["revision"]
    elif case in ("partial", "cross", "duplicate"):
        attempt["data"]["devices"] = {
            "partial": [],
            "cross": ["e", "f"],
            "duplicate": ["d", "d", "e"],
        }[case]
    elif case == "metric":
        data["metric"] = "other"
    elif case == "unit":
        data["unit"] = "s"
    elif case in ("zero", "boolean"):
        data["value"] = data["performance"]["mean_step_ms"] = 0 if case == "zero" else True
    elif case == "window":
        data["window"] = [1, 6]
    elif case in ("empty", "reversed", "boolean_window", "out_of_scope"):
        for m in timing_refs:
            d = index[m]["data"]
            d["window"] = d["settings"]["window"] = {
                "empty": [],
                "reversed": [6, 2],
                "boolean_window": [True, 6],
                "out_of_scope": [2, 7],
            }[case]
    elif case == "conflict":
        data["performance"]["mean_step_ms"] = 999
    elif case == "extra_measurement":
        timing_refs.append("measurement/unseen@1")
    monkeypatch.setattr(rt.store, "heads", lambda _: rows)
    view = evidence_links(rt, dict(links=dict(input=timing_refs)))
    assert "timing_arithmetic" not in view and view["direct_measurements"] == len(timing_refs)
