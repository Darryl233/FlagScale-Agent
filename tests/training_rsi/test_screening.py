"""Recompute only explicit task windows. No layout or candidate is selected."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from .test_native import LEASE, SETTINGS, call as call, launch, log, rt as rt
from flagscale_agent.react.training import reporting, screening
from flagscale_agent.react.training.measurements import Replay
from flagscale_agent.react.training.research_guard import ResearchGuard
from flagscale_agent.react.training.workflow import Workflow

RULE = "启用同组初筛复核，计时第 2 至 2 步，逐步损失绝对容差 0.001、相对容差 0.002。"
TASK = "$training-rsi\n启用 TrainingRSI 自动分工，单次后台委托超时 120 分钟。\n"


def bind(rt, text):
    return Workflow.bind(
        rt, SimpleNamespace(disabled=set()), [dict(role="user", content=TASK + text)]
    )


def test_exact_task_window_only(rt):
    assert bind(rt, RULE).screen_rule == dict(window=[2, 2], atol=0.001, rtol=0.002)
    for clause in (
        "",
        "~~~\n" + RULE + "\n~~~",
        RULE + "\n" + RULE,
        RULE.replace("至 2", "至 1"),
        RULE.replace("0.002", "NaN"),
    ):
        assert bind(rt, clause).screen_rule is None


def test_screen_registration_joins_verified_hosts_without_publishing_results(rt, call, monkeypatch):
    import sys

    from .test_cost_study import arg_log, inputs

    header, step = arg_log(dict(inputs(), train_iters=1)).split("iteration 1/1")
    jobs = {
        name: {"argv": [sys.executable, "-c", f"print({text!r})"]}
        for name, text in (("args", header), ("reporter", "iteration 1/1" + step))
    }
    call("experiment", "acquire", **LEASE)
    call("experiment", "submit", id="split", jobs=jobs, **LEASE)
    call("experiment", "wait", id="split", seconds=12)
    flow = bind(rt, RULE.replace("2 至 2", "1 至 1"))
    flow.bootstrap = False
    key = "settled/split@1"
    row = next(item for item in rt.store.heads("main") if item["ref"] == key)
    before = rt.store.heads("main")
    view = flow.deliver([row], {}, False)
    hint = view["unmeasured_screen_runs"][key]
    assert hint["formula_inputs"]["read_only_query"]["experiment"] == "split"
    assert hint["final_header_line"] == 1
    assert rt.store.heads("main") == before
    request = dict(hint["proposed_write"])
    assert request["endpoint"] == "reporter" and request["window"] == [1, 1]
    assert not flow._observe([row], {key: {"diagnostic_error": "changed"}})
    flow.screen_rule["window"] = [2, 2]
    assert not flow._observe([row], {})
    flow.screen_rule["window"] = [1, 1]
    result = call(request.pop("tool"), request.pop("action"), **request)
    assert result["ref"] == "measurement/split@1"
    assert "unmeasured_screen_runs" not in (flow.deliver([row], {}, False) or {})
    monkeypatch.setattr(
        "flagscale_agent.react.training.workflow.signal_summary",
        lambda *_: pytest.fail("re-scanned old logs"),
    )
    assert not flow._observe([row], {}, restoring=True)


def test_screen_registration_ignores_ambiguous_or_incomplete_output():
    rule = {"window": [4, 6]}
    complete = dict(last_iteration_header=dict(iteration=6, line=279))
    facts = dict(printed_train_iters={"a": {"value": 6}}, reported_progress={"b": complete})
    assert screening.registration("run", facts, rule)["proposed_write"]["endpoint"] == "b"
    facts["reported_progress"]["a"] = complete
    assert screening.registration("run", facts, rule) is None
    facts["reported_progress"] = {"b": dict(last_iteration_header=dict(iteration=5, line=278))}
    assert screening.registration("run", facts, rule) is None
    facts["reported_progress"] = {"b": complete}
    facts["printed_train_iters"]["b"] = {"value": 10}
    assert screening.registration("run", facts, rule) is None


def test_explicit_coverage_rule_only_qualifies_declared_sources(call, rt):
    from .test_initial_identity import SAMPLE, event
    from .test_native import CONTROL

    strict = "同组初筛与正式配对要求双方都声明完整的模型初态覆盖。"
    assert (
        "require_declared_initial" not in bind(rt, RULE + "\n~~~\n" + strict + "\n~~~").screen_rule
    )
    rule = bind(rt, RULE + "\n" + strict)
    assert rule.screen_rule["require_declared_initial"]
    marker = event(dict(SAMPLE, observed_numel=65, scope="full_declared"), "")
    for name in ("base", "partial", "full"):
        text = log()
        if name != "partial":
            text += "\n" + marker
        launch(call, name, text)
        call(
            "measure",
            "training",
            experiment=name,
            **SETTINGS,
            **(CONTROL if name != "base" else {}),
        )
    rt.workflow = rule
    checks = {x["observed"]: x for x in rule.status()["same_group_checks"]["checks"]}
    missing = checks["measurement/partial@1"]
    assert missing["status"] == "incomplete" and "initial_identity_coverage" in missing["missing"]
    assert checks["measurement/full@1"]["status"] == "recorded_fields_match"
    groups = [[["measurement/base@1", "A"], ["measurement/partial@1", "B"]]]
    call("measure", "pairs", id="unknown", groups=groups, error="diagnostic_only=true")
    assert not rt.store.history("comparison/unknown")
    assert call("measure", "pairs", diagnostic_only=True, groups=groups)["diagnostic_only"]
    groups[0][1][0] = "measurement/full@1"
    assert call("measure", "pairs", id="ok", groups=groups)["ref"] == "comparison/ok@1"
    assert reporting.snapshot(rt, Replay(rt.store))["comparisons"][0]["ref"] == "comparison/ok@1"
    call("experiment", "release", **LEASE)


def test_live_screen_scope_delivered_to_observer_and_report(call, rt):
    launch(call, "control", log())
    base = call("measure", "training", experiment="control", **SETTINGS)
    call("measure", "training", experiment="control", id="full", **dict(SETTINGS, window=[1, 2]))
    rule = bind(rt, RULE).screen_rule
    [one] = screening.inspect(rt.store, rt.store.heads("main"), rule)["checks"]
    assert one["status"] == "one_run_only"
    launch(call, "moved", log(loss=4).replace('"init"', '"different"'))
    observed = call("measure", "training", experiment="moved", **SETTINGS)
    launch(call, "same", log())
    call("measure", "training", experiment="same", **SETTINGS)
    call("experiment", "release", **LEASE)
    original = rt.store.heads("main")
    flow = rt.workflow = bind(rt, RULE)
    guard = rt.research_guard = ResearchGuard(rt, lambda _: None, lambda: "")
    flow._observe = lambda *_: None
    delta = flow.deliver([rt.store.lookup(observed["ref"])], {}, False)
    [mismatch] = delta["same_group_checks"]["checks"]
    assert mismatch["status"] == "mismatch"
    assert mismatch["reference"] == base["ref"] and mismatch["observed"] == observed["ref"]
    assert mismatch["mismatched_fields"] == ["initial_id"] and mismatch[
        "out_of_tolerance_steps"
    ] == [2]
    [note] = guard.packet(original, "finish")["decisions"]["diagnostic_windows"]
    assert note["failed_steps"] == [1, 2] and note["out_of_tolerance_steps"] == [2]
    assert note["same_declared_devices"]
    report = reporting.snapshot(rt, Replay(rt.store))
    assert [v["status"] for v in report["same_group_checks"]["checks"]] == [
        "mismatch",
        "recorded_fields_match",
    ]
    text = reporting.renderer.render(report)
    assert "同组初筛复核" in text and "initial_id" in text and "损失超差步 [2]" in text
    assert not report["comparisons"] and original == rt.store.heads("main")
    assert "未登记 baseline" in text
    assert "未核验 AB 与 BA 两种顺序" in text
    note = rt.store.record(
        "main", "evidence", "baselineA", {"title": "frozen"}, sources=[base["ref"]]
    )
    declaration = rt.store.record(
        "main", "baseline", "a", {"reference": base["ref"]}, sources=[note]
    )
    current = reporting.snapshot(rt, Replay(rt.store))
    assert declaration in current["sources"]
    assert "未绑定当前测量版本" in reporting.renderer.render(current)
    rt.store.record(
        "main",
        "baseline",
        "a",
        {"reference": base["ref"]},
        sources=[base["ref"], observed["ref"]],
        expected=1,
    )
    updated = reporting.snapshot(rt, Replay(rt.store))
    assert updated["baseline_declarations"] == [
        dict(ref="baseline/a@2", reference=base["ref"], measurements=[base["ref"], observed["ref"]])
    ]
    assert "单个合格布局可作为起点，声明及引用本身不证明可比或最优" in reporting.renderer.render(
        updated
    )
    p = Path("search/runs/moved/a/output.log")
    p.write_bytes(p.read_bytes() + b"\n")
    assert flow.status()["same_group_checks"]["checks"][0]["status"] == "unverified"


def test_early_incomplete_run_does_not_hide_later_complete_controls(call, rt):
    rule = bind(rt, RULE).screen_rule
    launch(call, "early", log(ms=1, evidence=False))
    early = call("measure", "training", experiment="early", **SETTINGS)["ref"]
    first = screening.inspect(rt.store, rt.store.heads("main"), rule)["checks"][0]
    for name, ms in (("later", 9), ("last", 5)):
        launch(call, name, log(ms=ms))
        call("measure", "training", experiment=name, **SETTINGS)
    call("experiment", "release", **LEASE)
    heads = rt.store.heads("main")
    observed = screening.inspect(rt.store, heads, rule)["checks"]
    assert [c["status"] for c in observed] == ["incomplete", "recorded_fields_match"]
    assert observed[0]["observed"] == early and "sample_id" in observed[0]["missing"]
    assert observed[1]["reference"] == "measurement/later@1"
    assert observed[1]["observed"] == "measurement/last@1"
    assert "sample_id" in first["incomplete_fields"][early]
    assert first["status"] == "one_run_only"
    assert rt.store.heads("main") == heads


def test_checked_on_incomplete_control_is_diagnostic_on_read_write_and_report(call, rt):
    launch(call, "partial", log(evidence=False))
    ref = call("measure", "training", experiment="partial", **SETTINGS)["ref"]
    launch(call, "later", log(ms=5))
    other = call(
        "measure", "training", experiment="later", reference=ref, atol=0.001, rtol=0.001, **SETTINGS
    )
    assert other["status"] == "checked" and other["workload_complete"] is False
    note = other["scope"]["numerical_use"]
    assert "仅诊断" in note and "不能作为收益证据" in note
    refs = [ref, other["ref"]]
    question = call(
        "research", "question", id="why", data={"question": "What changed?"}, sources=refs
    )
    point = call(
        "research",
        "record",
        kind="point",
        id="P1",
        data={
            "title": "hypothesis",
            "status": "verified-in-screening",
            "baseline": ref,
            "evidence": [other["ref"]],
        },
        sources=refs,
    )
    for row in [
        question,
        call("research", "get", ref=question["ref"]),
        point,
        call("research", "get", ref=point["ref"]),
    ]:
        assert row["measurement_links"]["numerical_use"] == {key: note for key in refs}
        assert row["measurement_links"]["submissions"][1]["value"] == other["value"]
    report = reporting.snapshot(rt, Replay(rt.store))
    assert note in reporting.renderer.render(report)
    independent = call("measure", "training", experiment="later", id="independent", **SETTINGS)
    launch(call, "complete", log(ms=6))
    complete = call(
        "measure",
        "training",
        experiment="complete",
        reference=independent["ref"],
        atol=0.001,
        rtol=0.001,
        **SETTINGS,
    )
    assert "未对照" in independent["scope"]["numerical_use"]
    assert "已核对" in complete["scope"]["numerical_use"]
    call("experiment", "release", **LEASE)


def test_missing_pair_implementation_visible_on_first_measurement_only_as_observation(call, rt):
    raw = log()
    without_digest = "\n".join(s for s in raw.splitlines() if "implementation" not in s)
    launch(call, "first", without_digest)
    base = call("measure", "training", experiment="first", **SETTINGS)
    assert base["workload_complete"] and base["pair_implementation"]["missing"] == ["a"]
    assert "pair_implementation" not in rt.store.lookup(base["ref"])["data"]
    assert call("measure", "verify", observed=base["ref"]) == base
    launch(call, "later", raw)
    trial = call("measure", "training", experiment="later", **SETTINGS)
    assert "pair_implementation" not in trial
    call(
        "measure",
        "pairs",
        id="first-pair",
        groups=[[[base["ref"], "A"], [trial["ref"], "B"]]],
        error="missing implementation digest per endpoint",
    )
    assert not rt.store.history("comparison/first-pair")
    call("experiment", "release", **LEASE)


def test_no_cross_group_fallback_or_missing_binding(call, rt):
    for name in ("first", "second"):
        launch(call, name, log())
        call("measure", "training", experiment=name, **SETTINGS)
    rows = rt.store.heads("main")
    rule = bind(rt, RULE).screen_rule
    trial = next(x for x in rows if x["ref"] == "attempt/second@1")
    trial["data"]["devices"] = ["not-d"]
    verdict = screening.inspect(rt.store, rows, rule)
    assert [c["status"] for c in verdict["checks"]] == ["one_run_only", "one_run_only"]
    trial["data"]["devices"] = []
    [remaining] = screening.inspect(rt.store, rows, rule)["checks"]
    assert remaining["measurements"] == ["measurement/first@1"]
    call("experiment", "release", **LEASE)


def test_explicit_common_windows_recomputed_at_publication(call, rt):
    launch(call, "base", log())
    base = call("measure", "training", experiment="base", **SETTINGS)
    launch(call, "alt", log(loss=1.0005))
    alt = call("measure", "training", experiment="alt", **SETTINGS)
    call("experiment", "release", **LEASE)
    rt.workflow = bind(rt, RULE)
    args = dict(observed=alt["ref"], reference=base["ref"], window=[2, 2], atol=0.001, rtol=0.001)
    before = rt.store.heads("main")
    for _ in range(2):
        call("measure", "verify", **args)
    assert rt.store.heads("main") == before
    doc = reporting.publish(rt)
    assert "主 Agent 指定的共同窗口复核" in doc["markdown"]
    assert "最大 loss 误差 0.0005 · 所在步 [2]" in doc["markdown"]
    rt.workflow = bind(rt, RULE)
    [entry] = reporting.snapshot(rt, Replay(rt.store))["requested_checks"]
    assert entry["request"] == args and entry["worst_steps"] == [2]
    call("measure", "training", experiment="alt", expected=1, **dict(SETTINGS, window=[1, 2]))
    assert not reporting.snapshot(rt, Replay(rt.store))["requested_checks"]


def test_pair_order_does_not_reassign_arms_or_mix_pairs():
    submitted = dict(a=1, b=2, c=3, d=4)
    groups = [[("a", "A"), ("b", "B")], [("c", "A"), ("d", "B")]]
    assert reporting.pair_order(groups, submitted) == dict(
        status="single_order", orders=["AB", "AB"]
    )
    groups[1] = [("c", "B"), ("d", "A")]
    assert reporting.pair_order(groups[::-1], submitted) == dict(
        status="both_orders", orders=["AB", "BA"]
    )
    assert reporting.pair_order(groups, dict(submitted, c=1.5))["status"] == "interleaved"
    assert reporting.pair_order(groups, dict(submitted, c=2))["status"] == "ambiguous"
