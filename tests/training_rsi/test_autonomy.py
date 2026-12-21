"""Exercise decisions, not a fixed order of workflow callbacks."""

from pathlib import Path

import pytest
from training_rsi.adapters import replay
from training_rsi.cli import main
from training_rsi.controller import Controller
from training_rsi.report import export
from training_rsi.runner import ExperimentWorker
from training_rsi.state import Conflict, State
from training_rsi.task import load_task


@pytest.fixture
def store(tmp_path):
    state = State(tmp_path / "search", load_task(Path(__file__).parent / "fixtures/replay.yaml"))
    yield state
    state.close()


class Decisions:
    def __init__(self, *steps):
        self.steps = iter(steps)
        self.seen = []

    def batch(self, views):
        self.seen.append(views)
        return [dict(reason="test decision", **next(self.steps)(v)) for v in views]


def screen(v):
    return dict(action="screen", layouts=[{"tp": 2}])


def baseline(v):
    return dict(action="baseline")


def finish(v):
    return dict(action="finish")


def dispatch(role, *, child=False, observed=False):
    def ask(v):
        plan = v["plans"][-1]["plan_id"] if child else v["baseline"]
        job = dict(role=role, plan_id=plan, goal="investigate")
        if observed:
            job["run_id"] = next(r["run_id"] for r in reversed(v["runs"]) if r["plan_id"] == plan)
        return dict(action="dispatch", jobs=[job])

    return ask


def profile(v):
    return dict(operation="profile")


def points(v):
    assert v["evidence"]["redo"]["ms"] == 70
    return dict(
        points=[
            dict(
                name="new-idea",
                source="redo",
                observation="exposed recompute",
                type="compute",
                level="model",
            )
        ]
    )


def design(v):
    return dict(
        opportunities=[v["opportunities"][0]["opportunity_id"]],
        edits={"recompute": "selective"},
        validation="check effective recompute",
    )


def trial(v):
    return dict(operation="trial")


def retest(v):
    assert v["feedback"][0]["residual_ms"] == 2
    return dict(operation="retest")


def test_coordinator_can_stop_without_profiling(store):
    policy = Decisions(screen, finish)
    status = Controller(store, policy=policy).drive()
    assert status["outcome"] == "baseline_only"
    assert status["runs"] == 5
    assert not any(r["kind"] == "profile" for r in store.rows("experiments"))


def test_coordinator_proposes_unlisted_layout_and_repairs_bad_order(store):
    def propose(v):
        assert all(l["mbs"] == 1 for l in v["layout_examples"])
        return dict(action="screen", layouts=[{"mbs": 2}])

    def broken(v):
        return dict(action="dispatch", jobs=[dict(role="experiment", plan_id=[], goal="verify")])

    def repair(v):
        assert "plan_id" in v["recent"][-1]["result"]["rejected"]
        assert v["plans"][-1]["layout"]["mbs"] == 2
        assert "config/" + v["plans"][-1]["plan_id"] in v["files"]
        return dispatch("experiment", child=True)(v)

    policy = Decisions(propose, baseline, broken, repair, profile, finish)
    Controller(store, policy=policy).drive()
    sampled = next(r for r in store.rows("experiments") if r["kind"] == "profile")
    assert store.get("plans", sampled["plan_id"])["layout"]["mbs"] == 2


def test_changed_receipt_blocks_further_decisions(store):
    def changed(v):
        rid = v["runs"][0]["run_id"]
        (store.root / "runs" / rid / "receipt.json").write_text("{}")
        return dict(action="screen", layouts=[{"tp": 1}])

    with pytest.raises(Conflict, match="receipt changed"):
        Controller(store, policy=Decisions(screen, changed)).drive()
    assert not store.status()["outcome"]


def test_coordinator_reorders_trial_after_failed_measurement(store, monkeypatch):
    original = replay.run
    attempts = []

    def fail_once(task, plan, order, work):
        receipt = original(task, plan, order, work)
        if order["kind"] == "trial":
            attempts.append(order["run_id"])
            if len(attempts) == 1:
                receipt["window"]["drained"] = False
        return receipt

    monkeypatch.setattr(replay, "run", fail_once)

    def retry(v):
        assert v["runs"][-1]["reason"] == "window_mismatch"
        return dispatch("experiment", child=True)(v)

    policy = Decisions(
        screen,
        baseline,
        dispatch("experiment"),
        profile,
        dispatch("attribution", observed=True),
        points,
        dispatch("design"),
        design,
        dispatch("experiment", child=True),
        trial,
        retry,
        trial,
        dispatch("experiment", child=True),
        retest,
        finish,
    )
    status = Controller(store, policy=policy).drive()
    assert len(set(attempts)) == 2
    assert status["outcome"] == "stable_speedup" and status["failed"] == 1


def test_autonomous_actions_and_recovery(store, monkeypatch):
    steps = (
        screen,
        baseline,
        dispatch("experiment"),
        profile,
        dispatch("attribution", observed=True),
        points,
        dispatch("design"),
        design,
        dispatch("experiment", child=True),
        trial,
        dispatch("experiment", child=True),
        retest,
        finish,
    )
    policy = Decisions(*steps)
    launched = []
    run = replay.run

    def track(task, plan, order, work):
        launched.append(order["run_id"])
        return run(task, plan, order, work)

    monkeypatch.setattr(replay, "run", track)
    orig = ExperimentWorker.record

    def crash(self, order, plan, raw):
        if order["kind"] == "retest":
            raise KeyboardInterrupt
        return orig(self, order, plan, raw)

    monkeypatch.setattr(ExperimentWorker, "record", crash)
    with pytest.raises(KeyboardInterrupt):
        Controller(store, policy=policy).drive()
    assert store.status()["pending"]
    monkeypatch.setattr(ExperimentWorker, "record", orig)
    result = Controller(store, policy=policy).drive()
    assert result["outcome"] == "stable_speedup"
    assert len(set(launched)) == len(launched) == 19
    assert store.rows("opportunities")[0]["name"] == "new-idea"
    assert len(policy.seen) == len(steps)
    assert policy.seen[-1][0]["best"] == result["best"]


def test_switch_branches_and_directed_remeasurement(store):
    def both(v):
        return dict(
            action="dispatch",
            jobs=[
                dict(role="experiment", plan_id=p["plan_id"], goal="look for stalls")
                for p in v["plans"]
            ],
        )

    capture = dict(global_ranks=[1], skip_steps=2, steps=1)
    case = store.task["replay"]["cases"][0]
    case["follow_up"] = case["trace"]

    def proposal(v):
        return dict(points=[], measurement_request=dict(capture, reason="check late join"))

    def investigate(v):
        return dict(
            action="dispatch",
            jobs=[
                dict(
                    role="attribution",
                    plan_id=v["baseline"],
                    run_id=v["runs"][-2]["run_id"],
                    goal="determine cause",
                )
            ],
        )

    def followup(v):
        report = v["recent"][-1]["result"][0]
        assert report["result"]["measurement_request"]["global_ranks"] == [1]
        return dict(
            action="dispatch", jobs=[dict(report["job"], role="experiment", operation="profile")]
        )

    def offline_reader(query):
        raise TimeoutError

    policy = Decisions(
        screen,
        baseline,
        both,
        profile,
        profile,
        investigate,
        proposal,
        followup,
        lambda v: dict(operation="profile", capture=capture),
        finish,
    )
    status = Controller(store, policy=policy, reader=offline_reader).drive()
    assert status["outcome"] == "baseline_only"
    assert len(policy.seen[3]) == 2
    assert policy.seen[0][0]["knowledge"]["status"] == "TimeoutError"
    profiles = [r for r in store.rows("experiments") if r["kind"] == "profile"]
    assert profiles[-1]["capture"] == capture
    assert profiles[-1]["follow_up_of"] == profiles[0]["run_id"]


def test_rejections_return_to_coordinator(store):
    policy = Decisions(
        screen,
        baseline,
        dispatch("experiment", child=True),
        retest_unverified,
        dispatch("attribution", observed=True),
        lambda v: dict(points=[dict(source="fake")]),
        finish,
    )
    status = Controller(store, policy=policy).drive()
    errors = [r["result"]["rejected"] for r in store.rows("job_results")]
    assert "candidate required" in errors[0] and "unobserved event" in errors[1]
    assert status["outcome"] == "baseline_only"
    assert not store.rows("opportunities")


def retest_unverified(v):
    return dict(operation="retest")


def test_agent_patch_persisted_and_reproducible(store, tmp_path):
    def suggest(v):
        return dict(
            module="example.layer",
            replacement="def f(x): return x * 2\n",
            opportunities=[v["opportunities"][0]["opportunity_id"]],
            validation="match hash",
        )

    store.task["search"]["editable_modules"] = {
        "example.layer": dict(text="def f(x): return x+x\n", extra_gib=[0, 0])
    }

    def use_patch(v):
        name = v["plans"][-1]["edits"]["patch"]
        store.task["replay"]["cases"][-1]["edits"] = {"patch": name}
        return dict(operation="trial")

    policy = Decisions(
        screen,
        baseline,
        dispatch("experiment"),
        profile,
        dispatch("attribution", observed=True),
        points,
        dispatch("design"),
        suggest,
        dispatch("experiment", child=True),
        use_patch,
        dispatch("experiment", child=True),
        retest_unverified,
        finish,
    )
    result = Controller(store, policy=policy).drive()
    assert result["outcome"] == "stable_speedup"
    export(store, tmp_path / "delivery")
    assert "+def f(x): return x * 2" in (tmp_path / "delivery/reproduce/changes.patch").read_text()
    assert (
        main(
            [
                "reproduce",
                str(tmp_path / "delivery/reproduce"),
                "--root",
                str(tmp_path / "reproduce"),
            ]
        )
        == 0
    )


def test_no_fallback_without_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAGSCALE_HOME", str(tmp_path / "home"))
    config = tmp_path / "model.yaml"
    config.write_text("provider: openai\n")
    monkeypatch.setenv("FLAGSCALE_AGENT_CONFIG", str(config))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    path = tmp_path / "search"
    assert (
        main(["run", str(Path(__file__).parent / "fixtures/replay.yaml"), "--root", str(path)]) == 2
    )
    assert main(["resume", str(path), "--offline"]) == 2
    assert main(["resume", str(path)]) == 2
    assert not (path / "runs").exists()
