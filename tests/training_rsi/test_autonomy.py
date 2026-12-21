"""One explicit native-agent request per operation, without a controller or model."""

from contextlib import closing
from pathlib import Path

import pytest
from training_rsi.adapters import replay
from training_rsi.cli import reproduce
from training_rsi.operations import Tools
from training_rsi.report import export
from training_rsi.runner import ExperimentWorker
from training_rsi.state import Conflict, State
from training_rsi.task import load_task


@pytest.fixture
def tools(tmp_path):
    task = load_task(Path(__file__).parent / "fixtures/replay.yaml")
    with closing(State(tmp_path / "search", task)) as state:
        api = Tools(state)
        api.initialize()
        yield api


def call(api, action, **kwargs):
    return api.apply(
        dict(id=str(len(api.state.rows("requests"))), action=action, reason="observed", **kwargs)
    )


def layout(api, tp=1, mbs=1):
    axes = dict(tp=tp, pp=1, cp=1, ep=1, etp=1, mbs=mbs)
    return call(api, "layout", layout=axes)["plan_id"]


def measure(api, pid, kind, **kw):
    return call(api, "measure", plan_id=pid, kind=kind, **kw)


def start(api):
    pid = layout(api)
    assert measure(api, pid, "screen_reference")["valid"]
    assert measure(api, pid, "screen")["valid"]
    call(api, "baseline", plan_id=pid)
    return pid


def propose(api, base, **edits):
    run = measure(api, base, "profile")
    view = api.snapshot("look", dict(role="attribution", plan_id=base, run_id=run["run_id"]))
    assert view["evidence"]["redo"]["ms"] == 70
    ids = call(
        api,
        "attribute",
        plan_id=base,
        run_id=run["run_id"],
        points=[
            dict(
                name="new-idea",
                source="redo",
                observation="exposed recompute",
                type="compute",
                level="model",
            )
        ],
    )["opportunities"]
    result = call(
        api,
        "design",
        plan_id=base,
        opportunities=ids,
        validation="check loaded implementation",
        **(edits or {"edits": {"recompute": "selective"}}),
    )
    assert "priority" not in result["prediction"]
    return result["plan_id"]


def pair(api, base, candidate, purpose):
    return call(api, "compare", control=base, candidate=candidate, purpose=purpose)["series_id"]


def test_no_implicit_reference_baseline_or_finish(tools):
    a, b = layout(tools), layout(tools, tp=2)
    assert not tools.state.rows("orders")
    with pytest.raises(ValueError, match="missing short"):
        measure(tools, b, "screen")
    measure(tools, a, "screen_reference")
    for pid in (a, b):
        assert measure(tools, pid, "screen")["valid"]
    assert tools.baseline is None
    with pytest.raises(KeyError):
        call(tools, "baseline")
    # Select the slower of two valid candidates, despite a tie threshold.
    tools.measurement["min_delta_ms"] = 100
    assert call(tools, "baseline", plan_id=b)["baseline"] == b
    with pytest.raises(ValueError, match="frozen"):
        call(tools, "baseline", plan_id=a)
    assert len(tools.state.rows("orders")) == 3
    assert not tools.resume()["outcome"]
    with pytest.raises(ValueError, match="reproduction"):
        call(tools, "finish", outcome="baseline_only", plan_id=b, run_id="missing")
    assert len(tools.state.rows("orders")) == 3
    replayed = measure(tools, b, "reproduce")
    result = call(tools, "finish", outcome="baseline_only", plan_id=b, run_id=replayed["run_id"])
    assert result["runs"] == 4 and result["best"] == b
    assert not tools.state.rows("comparisons")


def test_no_hidden_actions_when_budget_runs_out(tools):
    base = start(tools)
    tools.task["budget"]["max_runs"] = 2
    with pytest.raises(RuntimeError, match="budget"):
        measure(tools, base, "profile")
    assert not tools.resume()["outcome"]
    assert call(tools, "finish", outcome="blocked_budget")["best"] is None
    assert not tools.state.status()["pending"]


def test_retry_requires_same_request_and_never_replaces_a_receipt(tools):
    request = dict(id="first", action="measure", kind="smoke", plan_id=layout(tools), reason="test")
    row = tools.apply(request)
    assert tools.apply(request) == row and tools.state.status()["runs"] == 1
    with pytest.raises(Conflict):
        tools.apply(dict(request, reason="different"))
    (tools.state.root / "runs" / row["run_id"] / "receipt.json").write_text("{}")
    with pytest.raises(Conflict, match="receipt changed"):
        tools.apply(request)
    with pytest.raises(Conflict, match="receipt changed"):
        call(tools, "finish", outcome="blocked_evidence")


def test_unlisted_branch_and_targeted_followup(tools):
    base = start(tools)
    other = layout(tools, mbs=2)
    assert measure(tools, other, "screen")["valid"]
    assert tools.baseline == base
    case = tools.task["replay"]["cases"][0]
    case["follow_up"] = case["trace"]
    first = measure(tools, other, "profile")
    capture = dict(global_ranks=[1], skip_steps=2, steps=1)
    result = call(
        tools,
        "attribute",
        plan_id=other,
        run_id=first["run_id"],
        points=[],
        measurement_request=dict(capture, reason="check late join"),
    )
    assert result["measurement_request"]["global_ranks"] == [1]
    assert len([r for r in tools.state.rows("experiments") if r["kind"] == "profile"]) == 1
    measure(tools, other, "profile", follow_up_of=first["run_id"], capture=capture)
    last = tools.state.rows("experiments")[-1]
    assert last["follow_up_of"] == first["run_id"] and last["capture"] == capture
    with pytest.raises(ValueError, match="unobserved event"):
        call(
            tools,
            "attribute",
            plan_id=other,
            run_id=last["run_id"],
            points=[dict(name="x", source="fake")],
        )
    assert not tools.state.rows("opportunities")


def test_failed_trial_requires_explicit_retry(tools, monkeypatch):
    pid = propose(tools, start(tools))
    run = replay.run
    attempts = []

    def once(task, plan, order, work):
        raw = run(task, plan, order, work)
        attempts.append(order["run_id"])
        if len(attempts) == 1:
            raw["window"]["drained"] = False
        return raw

    monkeypatch.setattr(replay, "run", once)
    first = measure(tools, pid, "trial")
    assert not first["valid"] and first["reason"] == "window_mismatch"
    assert len(attempts) == 1 and not tools.resume()["outcome"]
    assert measure(tools, pid, "trial")["valid"]
    assert len(set(attempts)) == 2 and tools.state.rows("feedback")[0]["residual_ms"] == 2


def test_resume_interrupted_pair_never_promotes_or_launches_another_series(tools, monkeypatch):
    base = start(tools)
    candidate = propose(tools, base)
    measure(tools, candidate, "trial")
    submitted = []
    run = replay.run

    def track(task, plan, order, work):
        submitted.append(order["run_id"])
        return run(task, plan, order, work)

    def crash(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(replay, "run", track)
    with monkeypatch.context() as fault:
        fault.setattr(ExperimentWorker, "record", crash)
        with pytest.raises(KeyboardInterrupt):
            pair(tools, base, candidate, "candidate")
    assert tools.state.status()["pending"]
    with pytest.raises(ValueError, match="unfinished"):
        call(tools, "finish", outcome="blocked_budget")
    with closing(State(tools.state.root)) as state:
        proof = Tools(state).resume()
        assert proof["stable"] and proof["candidate"] == candidate
        assert not state.status()["pending"] and not Tools(state).unfinished()
    assert tools.leader == base and not tools.state.rows("promotions")
    assert len(set(submitted)) == len(submitted) == 6
    assert tools.resume()["runs"] == 10
    assert len(tools.state.rows("comparisons")) == 1


def test_delivery_is_explicit_and_requires_fresh_evidence(tools, tmp_path):
    tools.search["editable_modules"] = {
        "example.layer": dict(text="def f(x): return x+x\n", extra_gib=[0, 0])
    }
    base = start(tools)
    child = propose(tools, base, module="example.layer", replacement="def f(x): return x * 2\n")
    name = tools.plan(child)["edits"]["patch"]
    tools.task["replay"]["cases"][-1]["edits"] = {"patch": name}
    assert measure(tools, child, "trial")["valid"]
    tie = pair(tools, base, child, "candidate")
    with pytest.raises(ValueError, match="stable paired"):
        call(tools, "promote", plan_id=child, series_ids=["bogus"])
    assert call(tools, "promote", plan_id=child, series_ids=[tie])["plan_id"] == child
    first = measure(tools, child, "reproduce")
    with pytest.raises(ValueError, match="stable paired"):
        call(
            tools,
            "finish",
            plan_id=child,
            outcome="stable_speedup",
            run_id=first["run_id"],
            series_id=tie,
        )
    delivery = pair(tools, base, child, "delivery")
    with pytest.raises(ValueError, match="predates"):
        call(
            tools,
            "finish",
            plan_id=child,
            outcome="stable_speedup",
            run_id=first["run_id"],
            series_id=delivery,
        )
    final = measure(tools, child, "reproduce")
    status = call(
        tools,
        "finish",
        plan_id=child,
        outcome="stable_speedup",
        run_id=final["run_id"],
        series_id=delivery,
    )
    assert status["best"] == child
    export(tools.state, tmp_path / "delivery")
    bundle = tmp_path / "delivery/reproduce"
    assert "+def f(x): return x * 2" in (bundle / "changes.patch").read_text()
    assert reproduce(bundle, tmp_path / "fresh")["outcome"] == "reproduced"
