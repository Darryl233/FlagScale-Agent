import json
from pathlib import Path

import pytest
import yaml
from training_rsi.adapters import replay
from training_rsi.cli import main
from training_rsi.controller import Controller
from training_rsi.design import compose, peaks, predict, replay as step
from training_rsi.layouts import check_layout, make_plan
from training_rsi.runner import ExperimentWorker, Pending
from training_rsi.state import Conflict, State, publish, read
from training_rsi.task import load_task
from training_rsi.verify import validate_run

EXAMPLE = (
    Path(__file__).resolve().parents[2] / "flagscale_agent/skills/training-rsi/examples/task.yaml"
)


@pytest.fixture
def task():
    return load_task(EXAMPLE)


@pytest.fixture
def state(tmp_path, task):
    store = State(tmp_path / "run", task)
    yield store
    store.close()


def test_cli(tmp_path, capsys):
    folder = tmp_path / "search"
    out = tmp_path / "delivery"
    assert main(["run", str(EXAMPLE), "--root", str(folder)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["outcome"] == "stable_speedup"
    assert summary["best"] != summary["baseline"]
    assert summary["runs"] == 20
    for action in ("resume", "status"):
        assert main([action, str(folder)]) == 0
        assert json.loads(capsys.readouterr().out) == summary
    assert main(["export", str(folder), "--out", str(out)]) == 0
    metrics = read(out / "comparison/metrics.json")
    assert metrics["feedback"][0]["residual_ms"] == 2
    proof = metrics["comparisons"][-1]
    assert proof["noise_ms"] == 2
    assert proof["savings_ms"] == [8] * 3
    assert proof["throughput_gain"] == pytest.approx(100 / 92 - 1)
    assert "SIMULATION" in (out / "comparison/summary.md").read_text()
    hist = out / "history"

    def records(kind):
        return [json.loads(x)["data"] for x in (hist / f"{kind}.jsonl").read_text().splitlines()]

    assert any(d["action"] == "reject_layout" for d in records("decisions"))
    assert [r["arm"] for r in records("experiments") if r["kind"] == "retest"] == list("ABBAAB" * 2)
    plan = read(out / "reproduce/manifest.json")
    point = records("opportunities")[0]
    assert plan["opportunities"] == [point["opportunity_id"]]
    assert read(hist / "runs" / point["evidence_run_id"] / "receipt.json")["profiler"]
    assert main(["reproduce", str(out / "reproduce"), "--root", str(tmp_path / "fresh")]) == 0
    (out / "reproduce/reference.json").write_text("{}")
    assert main(["reproduce", str(out / "reproduce"), "--root", str(tmp_path / "tamper")]) == 2
    assert not (tmp_path / "tamper").exists()
    assert main(["run", str(EXAMPLE), "--root", str(folder)]) == 2


def test_layout(task):
    task["cluster"]["world_size"] = 32
    task["model"].update(num_experts=256)
    task["update"]["global_batch_size"] = 32
    layout = check_layout(task, dict(tp=2, ep=16, etp=1))
    assert (layout["dense_dp"], layout["expert_dp"], layout["num_microbatches"]) == (16, 2, 2)
    for raw in [{"tp": 3}, {"tp": 2, "mbs": 3}, {"pp": True}, {"ep": 7}, {"x": 1}]:
        with pytest.raises(ValueError):
            check_layout(task, raw)


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda r: r.update(profiler=True), "profiled_timing"),
        (lambda r: r["peak_gib"].pop(), "missing_rank_peak"),
        (lambda r: r.update(devices=["x", "x"]), "missing_rank"),
        (lambda r: r.update(initial_id="other"), "initial_id_mismatch"),
        (lambda r: r["updates"][1].update(loss=5), "numerical_error_loss"),
        (lambda r: r["updates"][1].update(loss=float("nan")), "nonfinite_loss"),
        (lambda r: r["updates"][0].update(sample_id="other"), "sample_sequence_mismatch"),
        (lambda r: r["updates"][0].update(skipped=True), "progress_mismatch"),
        (lambda r: r["updates"].pop(), "incomplete_updates"),
        (lambda r: r["window"].update(drained=False), "window_mismatch"),
        (lambda r: r.update(edits={}), "change_not_applied"),
        (lambda r: r.update(layout={}), "layout_not_applied"),
        (lambda r: r.update(config_id="foreign"), "config_id_mismatch"),
        (lambda r: r.update(environment="other"), "environment_mismatch"),
    ],
)
def test_fail_closed(task, mutate, reason):
    plan = make_plan(task, check_layout(task, {}), {"recompute": "selective"})
    order = {"kind": "trial", "run_id": "c"}
    row = replay.run(task, plan, order, None)
    reference = replay.run(task, make_plan(task, plan["layout"]), order, None)
    assert validate_run(task, plan, order, row, reference)["mean_ms"] == 92
    mutate(row)
    with pytest.raises(ValueError, match=reason):
        validate_run(task, plan, order, row, reference)


@pytest.mark.parametrize(
    "change",
    [
        {"step_ms": [99, 99, 100]},
        {"failure": "oom_rank_1"},
        {"metrics": {"loss": -1}},
        {"peak_gib": [33, 20]},
    ],
)
def test_ineffective_candidate_keeps_control(state, change):
    state.task["replay"]["cases"][-1].update(change)
    result = Controller(state).drive()
    assert result["outcome"] == "baseline_only"
    assert result["best"] == result["baseline"]
    assert result["device_hours"] == pytest.approx(2 * result["runs"] / 3600)


def test_budget_and_no_reference(state):
    state.task["budget"]["max_runs"] = 7
    summary = Controller(state).drive()
    assert summary["runs"] <= 7
    assert summary["outcome"] == "baseline_only"


def test_no_baseline(state):
    state.task["replay"]["cases"][0]["failure"] = "oom"
    summary = Controller(state).drive()
    assert summary["outcome"] == "blocked_no_baseline"
    assert summary["best"] is None


def test_recovery(state, monkeypatch):
    calls = []
    underlying = replay.run

    def track(*args):
        calls.append(args[2]["run_id"])
        return underlying(*args)

    monkeypatch.setattr(replay, "run", track)
    record = ExperimentWorker.record

    def interrupt(self, order, plan, raw):
        if len(calls) == 10:
            raise KeyboardInterrupt()
        return record(self, order, plan, raw)

    monkeypatch.setattr(ExperimentWorker, "record", interrupt)
    with pytest.raises(KeyboardInterrupt):
        Controller(state).drive()
    assert state.status()["pending"] == [calls[-1]]
    monkeypatch.setattr(ExperimentWorker, "record", record)
    assert Controller(state).drive()["outcome"] == "stable_speedup"
    assert len(calls) == len(set(calls)) == 20
    key = calls[-1]
    runner = ExperimentWorker(state)
    order = state.get("orders", key)
    raw = read(state.root / "runs" / key / "receipt.json")
    plan = state.get("plans", order["plan_id"])
    runner.record(order, plan, raw)
    with pytest.raises(Conflict):
        runner.record(order, plan, dict(raw, status="failed"))
    assert state.status()["runs"] == 20


def test_single_writer_and_ambiguous_submit(state, tmp_path):
    with state.writer(), pytest.raises(Conflict), state.writer():
        pass
    (tmp_path / "submitted").touch()
    with pytest.raises(Pending):
        ExperimentWorker(state).launch(tmp_path, {}, {})


def test_memory_and_resources(task):
    rows = [dict(rank=r, storage_id="params", start=0, end=10, gib=12) for r in range(2)]
    rows.extend(
        [
            dict(rank=0, storage_id="a", start=1, end=4, gib=10),
            dict(rank=0, storage_id="b", start=4, end=6, gib=8),
        ]
    )
    assert peaks(rows + [rows[0]], 2) == [22, 12]
    item = dict(
        name="fuse",
        edits={"tp_comm_overlap": True},
        requires=["free"],
        allocate=[dict(rank=0, storage_id="workspace", start=2, end=3, gib=12)],
    )
    free = dict(name="free", edits={"overlap_grad_reduce": True}, release=[[0, "a"]], allocate=[])
    measured = dict(peak_gib=[22, 12])
    trace = {"allocations": rows}
    assert predict(task, measured, trace, [item])["memory"] == "over"
    assert predict(task, measured, trace, [item, free])["memory"] == "fits"
    free["release"] = [[0, "b"]]
    assert predict(task, measured, trace, [item, free])["memory"] == "over"
    assert len(list(compose([item, free]))) == 2
    free["conflicts"] = ["fuse"]
    assert len(list(compose([item, free]))) == 1
    assert predict(task, measured, {}, [item])["memory"] == "unknown"
    events = [dict(id=i, after=[], resources=["L"], ms=4) for i in ("a", "b")]
    assert step(events) == 8
    events[1]["resources"] = ["M"]
    assert step(events) == 4
    with pytest.raises(ValueError):
        step(events, ["unknown"])


def test_agent_actions_and_readonly_hints(state):
    seen = []

    def policy(view):
        seen.append(view)
        assert view["knowledge"]["status"] == "TimeoutError"
        return dict(order=list(view["options"]), reason=f"decision-{view['role']}")

    def unavailable(query):
        raise TimeoutError()

    result = Controller(state, policy=policy, reader=unavailable).drive()
    assert result["outcome"] == "stable_speedup"
    assert [v["role"] for v in seen] == [
        "screen",
        "experiment",
        "attribute",
        "diagnose",
        "design",
        "experiment",
    ]
    screen, initial, main, diagnose, design, final = seen
    assert screen["model"]["seq_length"] == 128
    assert screen["trusted_layout"]["tp"] == 1
    assert {r["kind"] for r in initial["options"].values()} == {"smoke", "screen"}
    assert main["review"] == "decision-experiment"
    assert diagnose["focus"] == "decision-attribute"
    assert diagnose["capture"]["global_ranks"] == [0, 1]
    assert set(design["opportunities"]) == set(diagnose["options"])
    child = next(iter(design["options"].values()))
    parent = design["parents"][child["parent_plan_id"]]
    assert parent["mean_ms"] == diagnose["measurement"]["mean_ms"]
    assert parent["diagnosis"] == "decision-diagnose"
    assert any(c["purpose"] == "delivery" for c in final["comparisons"])
    assert set(initial["options"]).isdisjoint(final["options"])
    assert len(initial["options"]) + len(final["options"]) == result["runs"]
    assert all("trace" not in run for run in final["options"].values())


def test_non_authoritative_review_cannot_change_verdict(state):
    def policy(view):
        if view["role"] == "experiment":
            return dict(order=["unknown"], reason="invalid review")
        return dict(order=list(view["options"]), reason="test")

    status = Controller(state, policy=policy).drive()
    assert status["outcome"] == "stable_speedup"
    assert state.get("decisions", "review-final")["action"] == "review_unavailable"
    assert state.get("choices", "review-final") is None


def test_frozen_task_spec(tmp_path):
    task = yaml.safe_load(EXAMPLE.read_text())
    for key in ("model", "data", "update", "cluster"):
        publish(tmp_path / f"{key}.yaml", task[key])
        task[key] = {"inventory" if key == "cluster" else "spec": f"{key}.yaml"}
    path = tmp_path / "nested.yaml"
    publish(path, task)
    assert load_task(path) == load_task(EXAMPLE)


def test_agent_proposal_must_cite_event(state):
    state.task["search"]["switch_extra_gib"] = {"overlap_grad_reduce": [1, 1]}

    def policy(view):
        row = {"order": list(view["options"]), "reason": "overlap the observed transfer"}
        if view["role"] == "diagnose" and view["evidence"]:
            row["proposal"] = {"event_id": "comm", "switch": "overlap_grad_reduce"}
        return row

    Controller(state, policy=policy).drive()
    points = state.rows("opportunities")
    assert any(
        o["source"] == "comm" and o["edits"] == {"overlap_grad_reduce": True} for o in points
    )
    assert any(
        p["edits"] == {"overlap_grad_reduce": True, "recompute": "selective"}
        for p in state.rows("plans")
    )


def test_unobserved_event_rejected(state):
    def policy(view):
        row = {"order": list(view["options"]), "reason": "probe"}
        if view["role"] == "diagnose":
            row["proposal"] = {"event_id": "unknown", "switch": "overlap_grad_reduce"}
        return row

    with pytest.raises(ValueError, match="unobserved event"):
        Controller(state, policy=policy).drive()
    assert not any(p["edits"] for p in state.rows("plans"))


def test_budget_preserves_control_before_more_layouts(state):
    state.task["budget"]["max_runs"] = 4
    status = Controller(state).drive()
    assert status["outcome"] == "baseline_only" and status["runs"] <= 4


def test_targeted_capture_keeps_its_own_provenance(state):
    case = state.task["replay"]["cases"][0]
    case["follow_up"] = case["trace"]
    case["trace"] = {
        "measurement_request": dict(
            global_ranks=[1],
            skip_steps=2,
            steps=1,
            reason="resolve activation lifetime on last rank",
        )
    }
    status = Controller(state).drive()
    assert status["outcome"] == "stable_speedup"
    point = state.rows("opportunities")[0]
    detail = state.get("experiments", point["evidence_run_id"])
    assert detail["capture"] == dict(global_ranks=[1], skip_steps=2, steps=1)
    assert state.get("experiments", detail["follow_up_of"])["purpose"] == "inspect"


def test_rerank_related_plans_preserves_prediction(state):
    c = Controller(state)
    state.put("feedback", "first", dict(residual_ms=7, run_id="r1"))
    pred = dict(priority=4, savings_ms=4, predicted_ms=96, replay_error_ms=0)
    order = ["related", "independent"]
    queue = {k: ({"opportunities": [k]}, pred) for k in order}
    c.update_queue(order, queue, dict(plan_id="first", opportunities=["related"]))
    assert order == ["independent", "related"]
    assert pred["replay_error_ms"] == 0
    assert state.get("predictions", "related-2")["evidence_run"] == "r1"
