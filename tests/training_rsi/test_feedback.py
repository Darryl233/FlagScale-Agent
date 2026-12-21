"""Prediction errors should inform the next decision without rewriting earlier claims."""

import time
from contextlib import closing
from pathlib import Path

import pytest
from training_rsi.controller import Controller
from training_rsi.layouts import check_layout, make_plan
from training_rsi.state import State
from training_rsi.task import load_task

EXAMPLE = Path(__file__).parents[2] / "flagscale_agent/skills/training-rsi/examples/task.yaml"


@pytest.fixture
def experiment(tmp_path):
    task = load_task(EXAMPLE)
    with closing(State(tmp_path / "run", task)) as state:
        state.put("refs", "start", time.time())
        controller = Controller(state, policy=object())
        layout = check_layout(task, {})
        parent = make_plan(task, layout)
        child = make_plan(task, layout, {"recompute": "selective"}, parent, ["point"])
        controller.freeze(parent)
        controller.freeze(child)
        for oid, rid, source, hypothesis in [
            ("point", "profile-1", "event-1", "exposed recompute"),
            ("same-event", "profile-1", "event-1", "buffer lifetime"),
            ("same-cause", "profile-2", "event-2", "exposed recompute"),
            ("unrelated", "profile-3", "event-1", "late launch"),
        ]:
            state.put(
                "opportunities",
                oid,
                dict(opportunity_id=oid, evidence_run_id=rid, source=source, hypothesis=hypothesis),
            )
            state.put(
                "predictions",
                oid,
                dict(plan_id=oid, opportunities=[oid], predicted_ms=89, revision=1, priority=1),
            )
        pred = dict(
            plan_id=child["plan_id"],
            predicted_ms=80,
            peak_gib=[24, 25],
            revision=1,
            estimate={"uncertainty_ms": 3},
            savings_ms=20,
            opportunities=["point"],
        )
        yield controller, parent, child, pred


def test_residual_links_sibling_estimates_and_paired_parent(experiment):
    controller, parent, child, pred = experiment
    state = controller.state
    state.put("predictions", child["plan_id"], pred)
    original = state.rows("predictions")
    trial = controller.trial(child, pred, 0)
    review = state.get("reviews", trial["run_id"])
    assert review["residual_ms"] == 12 and review["tolerance_ms"] == 3
    assert {p["plan_id"] for p in review["related"]} == {"point", "same-event", "same-cause"}
    assert controller.confirm(child, {parent["plan_id"]: parent}, parent, parent)
    series = state.rows("comparisons")[0]
    check = state.get("reviews", series["series_id"])
    assert check["predicted_savings_ms"] == 20
    assert check["measured_savings_ms"] == 8
    assert state.rows("predictions") == original
    assert controller.trial(child, pred, 0) == trial
    assert len(state.rows("reviews")) == 2


def test_trial_reports_per_rank_excess_even_inside_time_margin(experiment):
    controller, _, child, pred = experiment
    pred.update(predicted_ms=91)
    controller.trial(child, pred, 0)
    assert controller.state.rows("reviews") == []
    pred.update(peak_gib=[24, 24])
    second = controller.trial(child, pred, 0, label="again")
    review = controller.state.get("reviews", second["run_id"])
    assert review["ranks_above_estimate"] == [1]


def test_oom_revisits_capacity_without_inventing_timings(experiment):
    controller, _, child, pred = experiment
    controller.task["replay"]["cases"][-1]["failure"] = "oom_rank_1"
    assert controller.trial(child, pred, 0) is None
    review = controller.state.rows("reviews")[0]
    assert review["kind"] == "smoke" and review["reason"] == "capacity"
    assert review["failure"] == "oom_rank_1"
    assert controller.state.rows("feedback") == []
