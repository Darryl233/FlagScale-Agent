"""A trial is a submission convenience, not a candidate or optimization selector."""

import sys
from types import SimpleNamespace

from .test_native import LEASE, SETTINGS, call as call, launch, log, rt as rt
from flagscale_agent.react.training.workflow import Workflow

TEXT = "启用 TrainingRSI 自动分工，单次后台委托超时 120 分钟。\n主 Agent 引用优化点或指定候选提交训练时，区分候选验证和自由探索。"
INLINE = dict(
    changes={"implementation": "my kernel"},
    forecast={
        "window": [2, 2],
        "metrics": {"mean_step_ms": 7, "peak_bytes": {"allocator": {"d": 210}}},
    },
)


def test_inline_trial_registered_before_submit_and_residual(call, rt):
    pt = call("research", "point", id="p", data={"title": "Investigate"})["ref"]
    intent = launch(
        call,
        "new",
        log(),
        sources=[pt],
        question="Try an intervention",
        trial=INLINE,
        investigation="focus",
    )
    assert "forecast_warnings" not in intent
    c = intent["candidate"]
    [p] = intent["bound_predictions"]
    assert rt.store.lookup(c)["data"]["points"] == [pt]
    assert rt.store.lookup(p)["data"]["candidate"] == c
    revisions = {r["ref"]: r["revision"] for r in rt.store.heads("focus")}
    assert revisions[c] < revisions[p] < revisions[intent["attempt"]]
    measured = call("measure", "training", experiment="new", **SETTINGS)
    assert len(measured["bound_forecasts"][p]["differences"]) == 2
    assert call("measure", "residual", forecast=p, observed=measured["ref"])["bound_before_intent"]
    call("experiment", "release", **LEASE)


def test_declared_trial_can_be_free_exploration_no_extra_objects(call, rt):
    pt = call("research", "point", id="p", data={"title": "A question"})["ref"]
    rt.workflow = Workflow.bind(
        rt, SimpleNamespace(disabled=set()), [dict(role="user", content=TEXT)]
    )
    args = dict(
        id="unscored", jobs={"a": {"argv": [sys.executable, "-c", "pass"]}}, **LEASE, sources=[pt]
    )
    call("experiment", "acquire", **LEASE)
    call("experiment", "submit", error="未提交", **args)
    assert not rt.store.history("attempt/unscored")
    intent = call("experiment", "submit", **args, trial="explore")
    assert not intent["bound_predictions"] and not intent["candidate"]
    assert rt.store.lookup(intent["attempt"])["data"]["trial"] == "explore"
    call("experiment", "wait", id="unscored", until_settled=True, seconds=10)
    call("experiment", "release", **LEASE)


def test_selected_candidate_without_point_still_declares_mode(call, rt):
    rt.workflow = Workflow.bind(
        rt, SimpleNamespace(disabled=set()), [dict(role="user", content=TEXT)]
    )
    candidate = call(
        "research", "candidate", id="alt", data={"title": "change", "changes": "alternative"}
    )["ref"]
    args = dict(
        id="repeat",
        jobs={"a": {"argv": [sys.executable, "-c", "pass"]}},
        **LEASE,
        candidate=candidate,
    )
    call("experiment", "acquire", **LEASE)
    call("experiment", "submit", error="未提交", **args)
    assert not rt.store.history("attempt/repeat")
    result = call("experiment", "submit", **args, trial={"forecast": INLINE["forecast"]})
    assert result["candidate"] == candidate and not rt.store.history("candidate/inline-repeat")
    [prediction] = result["bound_predictions"]
    assert rt.store.lookup(prediction)["data"]["candidate"] == candidate
    call("experiment", "wait", id="repeat", until_settled=True, seconds=10)
    result = call("experiment", "submit", **dict(args, id="free"), trial="explore")
    assert result["candidate"] == candidate and not result["bound_predictions"]
    call("experiment", "wait", id="free", until_settled=True, seconds=10)
    call("experiment", "release", **LEASE)


def test_trial_metadata_rolled_back_on_failed_reservation(call, rt):
    rt.ensure()
    rt.store.record("main", "attempt", "old", dict(devices=["d"], endpoints=["a"]))
    call("experiment", "acquire", **LEASE)
    call(
        "experiment",
        "submit",
        id="clash",
        jobs={"a": {"argv": [sys.executable, "-c", "pass"]}},
        **LEASE,
        trial=INLINE,
        error="settle",
    )
    assert not rt.store.history("candidate/inline-clash")
    assert not rt.store.history("prediction/inline-clash")
    assert not rt.store.history("attempt/clash")


def test_inline_scalar_peak_is_visible_but_never_expanded_to_devices(call, rt):
    from flagscale_agent.react.training import focus

    trial = dict(
        changes="pin warmup batch",
        forecast=dict(window=[2, 2], metrics=dict(mean_step_ms=8, peak_bytes=56565000000)),
    )
    intent = launch(call, "scalar", log(), trial=trial)
    assert "peak_bytes[source][device]" in " ".join(intent["forecast_warnings"])
    [ref] = intent["bound_predictions"]
    saved = rt.store.lookup(ref)["data"]
    assert saved["metrics"] == trial["forecast"]["metrics"]
    assert focus._details(ref, saved)["unmapped_peak_estimate"] == 56565000000
    measured = call("measure", "training", experiment="scalar", **SETTINGS)
    joined = measured["bound_forecasts"][ref]
    assert joined["matched_metrics"] == ["mean_step_ms"]
    assert "peak_bytes" in joined["excluded_metrics"]
    assert len(rt.store.history("attempt/scalar")) == 1
    call("experiment", "release", **LEASE)


def test_repeat_submit_fields_reuse_exact_candidate_and_prediction_without_trial(call, rt):
    rt.workflow = Workflow.bind(
        rt, SimpleNamespace(disabled=set()), [dict(role="user", content=TEXT)]
    )
    first = launch(call, "first", log(), trial=INLINE)
    c = first["candidate"]
    [p] = first["bound_predictions"]
    assert first["submit_fields"] == {"candidate": c, "prediction": p}
    args = dict(id="rerun", jobs={"a": {"argv": [sys.executable, "-c", "pass"]}}, **LEASE)
    msg = call(
        "experiment",
        "submit",
        **args,
        sources=[c],
        trial=INLINE,
        error="bind an existing candidate",
    )
    assert "顶层 candidate" in msg
    msg = call(
        "experiment",
        "submit",
        **args,
        candidate=c,
        sources=[c, p],
        trial={"forecast": INLINE["forecast"]},
        error="inline trial",
    )
    assert "sources 中的 prediction/" in msg
    msg = call("experiment", "submit", **args, candidate=c, sources=[c, p], error="未提交")
    assert "顶层 candidate、prediction" in msg
    assert not rt.store.history("attempt/rerun")
    rt.acknowledge(rt.pending())
    repeat = launch(call, "rerun", log(), **first["submit_fields"])
    assert repeat["candidate"] == c and repeat["bound_predictions"] == [p]
    assert not rt.store.history("prediction/inline-rerun")
    assert not rt.store.history("candidate/inline-rerun")
    call("experiment", "release", **LEASE)
