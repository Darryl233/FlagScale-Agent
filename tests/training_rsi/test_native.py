"""Local CPU-only experiments with the installed registry and actual detached observers."""

import json
import sys
import time
from pathlib import Path

import pytest

from .test_parallel_profile import example
from .test_runtime import rt as rt
from flagscale_agent.react.guard import GuardContext
from flagscale_agent.react.tools import ToolRegistry
from flagscale_agent.react.training.profile import training_tools
from flagscale_agent.react.training.routing import TrainingRoute


@pytest.fixture
def call(rt):
    api = training_tools(ToolRegistry(), rt)

    def invoke(tool, action, error=None, **kwargs):
        raw = api.execute(tool, action=action, **kwargs)
        if error:
            assert raw.startswith("ERROR") and error in raw, raw
            return raw
        assert not raw.startswith("ERROR"), raw
        return json.loads(raw)

    return invoke


def log(loss=1.0, ms=8, implementation="A", evidence=True):
    entries = [
        dict(kind="implementation", digest=implementation),
        dict(kind="peak", device="d", bytes=220, source="allocator"),
    ]
    rows = []
    for i in (1, 2):
        if evidence:
            entries.append(
                dict(
                    kind="update",
                    iteration=i,
                    initial_id="init",
                    sample_id=f"s{i}",
                    mask_id="mask",
                    loss_mask_id="mask",
                    reported_tokens=4,
                    tokens=4,
                    updated=True,
                )
            )
        rows.append(
            dict(
                iteration=i,
                step_ms=ms if i == 2 else 20,
                samples=1,
                consumed=i,
                skipped=False,
                loss=1 if i == 1 else loss,
            )
        )
    return "\n".join([*("TRAINING_RSI " + json.dumps(e) for e in entries), *map(json.dumps, rows)])


LEASE = dict(owner="o", devices=["d"])
SETTINGS = dict(adapter="jsonl", total=2, window=[2, 2], endpoint="a", seq_length=4)
CONTROL = dict(reference="measurement/base@1", atol=0.001, rtol=0.001)


def launch(call, name, text, **settings):
    call("experiment", "acquire", **LEASE)
    jobs = {
        "a": {"argv": [sys.executable, "-c", f"print({text!r})"]},
        "b": {
            "argv": [
                sys.executable,
                "-c",
                'print(\'TRAINING_RSI {"kind":"implementation","digest":"module"}\')',
            ],
            "transport": [sys.executable, "-B", "-"],
            "directory": str(Path.cwd() / ("remote-" + name)),
        },
    }
    intent = call("experiment", "submit", id=name, jobs=jobs, **LEASE, **settings)
    result = call("experiment", "wait", id=name, seconds=12)
    assert "settled" in result, (result, Path(f"search/observers/{name}.log").read_text())
    return intent


def test_missing_training_audit_is_exhaustive_read_only_and_preserves_strict_finish(call, rt):
    launch(call, "control", log())
    template = call("measure", "training", experiment="control", **SETTINGS)["ref"]
    launch(call, "diagnostic", log(), purpose="diagnostic")
    launch(call, "missing", log(evidence=False))
    launch(call, "ready", log())
    launch(call, "broken", log() + '\nTRAINING_RSI {"kind":"unknown"}')
    pending = ["broken", "missing", "ready"]
    report = call("report", "generate")
    assert report["unmeasured_training"] == pending
    assert "成功退出但缺少测量的训练共 3 次" in report["markdown"]
    before = rt.store.heads("main")
    delivery = Path("delivery/measurements.json").read_bytes()
    error = call("research", "finish", outcome="complete", summary="test", error="requires measure")
    assert all(run in error for run in pending)
    call("report", "audit", error="settings_from")
    audit = call("report", "audit", settings_from=template)
    assert audit["diagnostic_only"] and audit["settings_from"] == template
    checks = audit["unmeasured_training"]
    assert sorted(checks) == pending
    assert checks["missing"] == {"parsed": True, "workload_complete": False}
    assert checks["ready"] == {"parsed": True, "workload_complete": True}
    assert not checks["broken"]["parsed"] and checks["broken"]["error"]
    assert rt.store.heads("main") == before
    assert Path("delivery/measurements.json").read_bytes() == delivery
    call("measure", "training", experiment="ready", **SETTINGS)
    assert call("report", "generate")["unmeasured_training"] == ["broken", "missing"]
    call("research", "finish", outcome="complete", summary="test", error="requires measure")


def test_stated_questions_keep_trial_scope_and_current_sources(call, rt):
    original = call(
        "research",
        "record",
        kind="evidence",
        id="overlap",
        data={"gaps": ["device waits"], "scope": {"step": 3}},
    )["ref"]
    launch(
        call,
        "local",
        log(),
        purpose="diagnostic",
        sources=[original],
        question="Is the changed branch used?",
        gaps=["criticality?"],
    )
    attempt = "attempt/local@1"
    before = call("research", "questions")
    assert before[original]["declared_scope"] == {"step": 3}
    assert before[original]["used_by"] == [attempt]
    assert before[attempt]["question"] == "Is the changed branch used?"
    assert before[attempt]["gaps"] == ["criticality?"]
    assert before[attempt]["purpose"] == "diagnostic"
    corrected = call(
        "research",
        "record",
        kind="evidence",
        id="overlap",
        expected=1,
        data={"unverified": "which consumer?", "summary": "new data"},
    )["ref"]
    call("research", "record", kind="evidence", id="text", data={"summary": "not verified?"})
    explicit = call("research", "record", kind="question", id="q1", data={"gaps": ["rank?"]})["ref"]
    index = rt.summary(compact=True)["question_index"]
    after = call(**index["read_only_query"])
    assert set(index["refs"]) == set(after) == {corrected, attempt, explicit}
    assert after[explicit]["gaps"] == ["rank?"]
    assert after[corrected]["unverified"] == "which consumer?"
    assert after[attempt]["changed_sources"] == {original: corrected}
    assert after[attempt]["sources"] == [original]
    call("experiment", "release", **LEASE)


def test_new_measurement_returns_linked_questions_without_rewriting_history(call, rt):
    s = rt.store
    contract = s.record("main", "delegation", "w", {"role": "experiment", "issue": "timing"})
    worker = s.record("runtime", "worker", "w", {"status": "DONE"}, sources=[contract])
    issue = s.record("main", "evidence", "timing", {"gaps": ["waiting rank?"]}, sources=[worker])
    separate = s.record("main", "evidence", "unrelated", {"question": "other?"})
    note = rt.checkpoint("agenda", sources=[separate])["ref"]
    point = call("research", "point", id="p", data={"title": "wait", "evidence": [issue]})["ref"]
    candidate = call(
        "research",
        "candidate",
        id="c",
        sources=[note],
        data={"title": "trial", "points": [point], "changes": ["module"]},
    )
    pending = candidate["linked_questions"]["questions"]
    assert set(pending) == {issue}
    assert pending[issue]["worker_sources"][worker] == {"role": "experiment", "issue": "timing"}
    launch(call, "work", log(), candidate=candidate["ref"])
    observed = call("measure", "training", experiment="work", **SETTINGS)
    assert observed["linked_questions"]["questions"] == pending
    for ref in ("attempt/work", "settled/work"):
        read = call("research", "get", ref=ref)
        assert read["linked_questions"]["questions"] == pending
        assert "research.get" in read["run_facts"]["measurement_source"]
    assert "linked_questions" not in s.lookup(observed["ref"])["data"]
    update = s.record(
        "main", "evidence", "timing", {"gaps": ["consumer?"]}, sources=[separate], expected=1
    )
    next_contract = s.record(
        "main", "delegation", "follow", {"role": "attribution"}, sources=[update]
    )
    for ref in [candidate["ref"], observed["ref"]]:
        trail = call("research", "get", ref=ref)["linked_questions"]["questions"]
        assert set(trail) == {update}
        assert trail[update]["revises_inputs"] == [issue]
        assert trail[update]["on_current_path"] is False
        assert trail[update]["delegated_to"][next_contract]["role"] == "attribution"
    assert "linked_questions" not in s.with_questions("other", {"ref": observed["ref"]})
    call("experiment", "release", **LEASE)


def test_real_submission_and_correction(call, rt):
    call("research", "record", kind="measurement", id="madeup", data={"value": 1}, error="measure")
    point = call("research", "point", id="p", data={"title": "stalled"})["ref"]
    candidate = call(
        "research",
        "candidate",
        id="c",
        data=dict(title="streams", points=[point], changes=[{"patch": "custom.cu"}]),
    )["ref"]
    call("research", "point", id="p", expected=1, data={"title": "revised"})
    assert call("research", "related", ref=point)["used_by"] == [candidate]
    assert call("research", "get", ref=point)["current"] == "point/p@2"
    assert len(call("research", "history", ref="point/p")) == 2
    forecast = call(
        "research",
        "record",
        kind="prediction",
        id="cost",
        data={
            "candidate": candidate,
            "window": [2, 2],
            "metrics": {"mean_step_ms": 5, "peak_bytes": {"allocator": {"d": 205}}},
        },
    )
    prediction = forecast["ref"]
    assert forecast["submit_fields"] == {"candidate": candidate, "prediction": prediction}
    unbound = launch(call, "base", log(), investigation="main")
    assert unbound["bound_predictions"] == []
    call("research", "finish", outcome="complete", summary="test", error="requires measure")
    base = call("measure", "training", experiment="base", **SETTINGS)
    assert base["performance"]["tokens_s"] == 500
    assert base["scope"]["total"] == 2 and base["scope"]["window"] == [2, 2]
    assert base["scope"]["reference"] is None and not base["scope"]["initial_id_compared"]
    assert base["scope"]["mfu_source"] is None
    assert "scope" not in rt.store.lookup(base["ref"])["data"]
    bound = launch(call, "try", log(1.01, 6, "B"), **forecast["submit_fields"])
    assert bound["bound_predictions"] == [prediction]
    failed = call("measure", "training", experiment="try", **SETTINGS, **CONTROL)
    assert failed["failed_steps"] == [2]
    assert failed["scope"]["reference"] == base["ref"]
    assert failed["scope"]["compared_steps"] == {"first": 1, "last": 2}
    assert failed["scope"]["initial_id_compared"] and failed["scope"]["failed_steps"] == [2]
    group = [[["measurement/base@1", "A"], [failed["ref"], "B"]]]
    call("measure", "pairs", groups=group, id="ab", error="failed validation")
    corrected = call(
        "measure", "training", experiment="try", expected=1, **SETTINGS, **dict(CONTROL, atol=0.02)
    )
    assert corrected["ref"] == "measurement/try@2"
    call("measure", "verify", observed=failed["ref"], error="superseded")
    assert "read_only_query" not in call("research", "get", ref=failed["ref"])
    diff = call("measure", "residual", observed=corrected["ref"], forecast=prediction)
    assert diff["scope"]["failed_steps"] == []
    delta = call("research", "compare", observed=corrected["ref"], reference=base["ref"])
    assert delta["scopes"] == {r["ref"]: r["scope"] for r in (base, corrected)}
    assert delta["reported_peak_changes"]["allocator"]["observed_minus_reference_bytes"] == {"d": 0}
    assert delta["matched_peak_deltas"]["allocator"]["matched_devices"] == 1
    assert diff["bound_before_intent"] and sorted(d["residual"] for d in diff["differences"]) == [
        1,
        15,
    ]
    call("measure", "pairs", groups=group, id="ab", error="superseded")
    group[0][1][0] = corrected["ref"]
    pair = call("measure", "pairs", groups=group, id="ab")
    assert pair["step_reduction_percent"] == 25
    note = call(
        "research",
        "record",
        kind="evidence",
        id="pair-note",
        data={"summary": "analysis"},
        sources=[corrected["ref"], base["ref"], pair["ref"]],
    )
    provenance = note["measurement_links"]
    assert provenance["registrations"][pair["ref"]]["same_measurement_set"]
    assert provenance["registrations"][pair["ref"]]["cited"]
    assert [s["attempt"] for s in provenance["submissions"]] == ["base", "try"]
    assert provenance["submissions"][1]["candidate"] == candidate
    assert call("research", "get", ref=note["ref"])["measurement_links"] == provenance
    assert "measurement_links" not in rt.store.lookup(note["ref"])["data"]
    assert pair["pairs"][0]["window_rows"] == [
        dict(iteration=2, A={"step_ms": 8}, B={"step_ms": 6}, a_minus_b_ms=2)
    ]
    board = call("research", "board")
    assert {r["ref"]: r["scope"] for r in board["measurement"]} == delta["scopes"]
    assert {r["ref"]: call(**r["read_only_query"]) for r in board["measurement"]} == {
        r["ref"]: r for r in (base, corrected)
    }
    assert board["candidate"][0]["older_inputs"] == [point]
    assert "attempt/try@1" in board["candidate"][0]["used_by"]
    assert board["attempt"][0]["status"] == "settled"
    assert [a["bound_predictions"] for a in board["attempt"]] == [[], [prediction]]
    call("research", "finish", outcome="complete", summary="提升 90%", error="qualitative")
    assert rt.finish is None
    result = call("research", "finish", outcome="complete", summary="见实测。")
    assert "25%" in result["summary"]
    assert pair["ref"] in result["summary"] and "覆盖 2 个测量版本" in result["summary"]
    assert "未对照" in result["summary"] and "初态 ID" in result["summary"]
    assert json.loads(Path("delivery/measurements.json").read_text())["scopes"] == delta["scopes"]
    assert "measurement/try@1" not in Path("delivery/measurements.md").read_text()
    call("measure", "training", experiment="try", expected=2, **SETTINGS, **CONTROL)
    board = call("research", "board")
    assert board["report"][0]["needs_recompute"] and board["comparison"][0]["needs_recompute"]
    refreshed = call("research", "get", ref=note["ref"])["measurement_links"]
    assert refreshed["registrations"] == {}
    assert refreshed["unavailable_or_stale"] == sorted([pair["ref"], corrected["ref"]])
    assert refreshed["outside_registered_pairs"] == [base["ref"]]
    out = call("report", "generate")
    assert "25%" not in out["markdown"]
    call("measure", "training", experiment="base", expected=1, **SETTINGS)
    call("report", "generate", error="superseded")
    facts = call("research", "get", ref="attempt/try")["run_facts"]
    stale = facts["measurements"]["measurement/try@3"]
    assert "superseded" in stale["unverified"]
    assert "value" not in stale and "recomputed" not in stale
    assert "output_sha256" in facts["verified"]
    call("experiment", "release", **LEASE)


def test_profile_scenarios_expose_path_switch_without_changing_original(call):
    events = [
        dict(id="late", ms=80),
        dict(id="early", ms=23),
        dict(id="exchange", ms=5, after=["late", "early"]),
        dict(id="consumer", ms=12, after=["exchange"]),
        dict(id="prefetch", ms=89),
        dict(id="join", ms=8, after=["consumer", "prefetch"]),
    ]
    path = Path("graph.json")
    path.write_text(json.dumps(events))

    def query(error=None, **filters):
        return call("profile", "critical_path", input=str(path), filters=filters, error=error)

    result = query(
        measured_ms=105.2,
        scenarios={
            "late": {"late": 58},
            "prefetch": {"prefetch": 44.5},
            "both": {"late": 58, "prefetch": 44.5},
            "slower": {"exchange": 7},
        },
    )
    assert result["duration_ms"] == 105 and result["replay_error_ms"] == pytest.approx(0.2)
    cases = result["scenarios"]
    assert cases["late"]["savings_ms"] == 8 and cases["late"]["path"] == ["prefetch", "join"]
    assert cases["prefetch"]["savings_ms"] == 0
    assert cases["both"]["savings_ms"] == 22
    assert cases["slower"]["savings_ms"] == -2
    assert query()["duration_ms"] == 105 and json.loads(path.read_text()) == events
    query("unknown events", scenarios={"other": {"absent": 2}})
    query("invalid duration", scenarios={"other": {"late": -1}})
    query("choose one", scenarios={"other": {"late": 1}}, zero=["early"])


def test_incomplete_proof_and_tamper(call):
    launch(call, "base", log(evidence=False))
    r = call("measure", "training", experiment="base", **SETTINGS)
    assert not r["workload_complete"] and "tokens_s" not in r["performance"]
    Path("search/runs/base/b/output.log").write_text("changed")
    call("report", "generate", error="log digest")
    call("measure", "verify", observed=r["ref"], error="log digest")


def test_native_profile(call, tool, tmp_path):
    files, path, _ = example(tool, tmp_path)
    call(
        "profile",
        "build",
        shards=[[str(f)] for f in files],
        reports=[str(path)],
        output="graph",
        workers=2,
    )
    result = call("profile", "query", graph="graph")
    assert result["graph_id"]
    assert call("profile", "events", graph="graph", filters={"limit": 2, "rank": [2]})
    call("profile", "replay", graph="graph", output="replay", workers=2)
    assert call(
        "profile",
        "query",
        graph="graph",
        replay="replay",
        view="events",
        filters={"limit": 2, "path": True},
    )


def test_no_process_group_signal_or_detached_retry_on_lost_receipt(rt):
    rt.ensure()
    guard = TrainingRoute(rt)

    def verdict(command, **kw):
        return guard.check_pre(
            GuardContext(tool_name="shell", tool_args=dict(command=command, **kw))
        )

    rt.store.record("main", "attempt", "one", dict(jobs={"a": {}}))
    for cmd in (
        "kill -TERM -$PG",
        r"kill -TERM -\$PG",
        "kill -9 -- -1024",
        'python -c "import os; os.killpg(42,15)"',
    ):
        assert "experiment(stop" in verdict(cmd).message
    assert not verdict("grep 'os.killpg(' source.py")
    assert not verdict("kill -9 1024")
    rt.store.record("observer", "observation_lost", "one", dict(status="unknown"))
    for cmd in ("python configs/custom.py launch sample", "docker exec -d test train.sh"):
        assert verdict(cmd).action == "block"
    assert not verdict("python configs/custom.py status sample")
    assert not verdict("python configs/custom.py launch sample", attempt={"id": "other"})
    rt.store.record("observer", "settled", "one", dict(receipts={}))
    assert not verdict("python configs/custom.py launch sample")


def test_training_guard_keeps_code_open(rt):
    check = TrainingRoute(rt).check_pre

    def verdict(cmd):
        return check(GuardContext(tool_name="shell", tool_args=dict(command=cmd)))

    assert verdict("python -m torch.distributed.run launch.py").action == "block"
    assert verdict("awk '/lm loss:/ {print $3}' log").action == "inject"
    assert not verdict("grep 'lm loss:' log")
    timer = verdict("awk '/max time across ranks/ {print $1}' log")
    assert timer.action == "inject" and "measure(timers" in timer.message
    assert not verdict("grep 'max time across ranks' log")
    for cmd in (
        "sqlite3 -readonly search/state.sqlite 'select ref from records'",
        "python -c \"import sqlite3; sqlite3.connect('file:/run/search/state.sqlite?mode=ro')\"",
    ):
        notice = verdict(cmd)
        assert notice.action == "inject" and "measure(verify" in notice.message
    assert not verdict("sqlite3 custom.sqlite 'select * from samples'")
    assert not verdict("ls -l search/state.sqlite")
    assert not verdict("python build_custom_kernel.py")
    assert not check(GuardContext(tool_name="write_file", tool_args={"content": "// new kernel"}))
    assert not check(GuardContext(assistant_text="[NEED_USER_INPUT]", llm_responded=True))
    assert not check(GuardContext(assistant_text="[TASK_COMPLETE]", llm_responded=True)).overridable


def test_manifest_comparison_without_submitted_artifact_changes(call):
    from flagscale_agent.react.training.diagnostics import identity

    call("experiment", "acquire", **LEASE)
    Path("entry.py").write_text("pass")
    for name in ("first", "second"):
        manifest = identity.manifest({"entry": "entry.py"}, {"cache": "private-" + name})
        marker = json.dumps(dict(kind="implementation", digest=manifest["digest"]))
        text = ("RSI_IMPLEMENTATION " + json.dumps(manifest)) * 2
        cmd = [sys.executable, "-c", f"print({text!r}); print('TRAINING_RSI {marker}')"]
        call("experiment", "submit", id=name, jobs={"node": {"argv": cmd}}, **LEASE)
        call("experiment", "wait", id=name, seconds=12)
    data = call("experiment", "diagnose", id="second", compare_id="first", view="summary")
    endpoint = data["submission_delta"]["implementation_comparison"]["node"]
    assert endpoint["same_digest"] is False
    result = endpoint["manifest"]
    assert result["verified"] and result["reports"] == [2, 2]
    assert result["files_sha256"]["changed_count"] == 0
    assert result["settings"] == {"changed_count": 1, "changed_keys": ["cache"]}
    assert "private-" not in json.dumps(endpoint)
    assert "coverage_review" not in data["submission_delta"]


def test_manifest_refuses_unbound_conflicting_or_partial_reports(tmp_path):
    from flagscale_agent.react.training.diagnostics import identity

    src = tmp_path / "entry.py"
    src.write_text("pass")
    first = identity.manifest({"entry": src})
    second = identity.manifest({"entry": src}, {"mode": 2})
    marker = [{"digest": first["digest"]}]
    one = identity.ManifestIndex()
    one.add(first)
    assert not one.compare(one, marker, [])["verified"]
    assert not one.compare(one, marker, marker * 2)["verified"]
    for report in (second, {}, dict(first, settings={"x": 4})):
        other = identity.ManifestIndex()
        other.add(first)
        other.add(report)
        assert not one.compare(other, marker, marker)["verified"]


def test_callback_hint_uses_completed_draft_without_reading_or_running_it(rt):
    check = TrainingRoute(rt).check_post
    source = (
        "raise AssertionError('never execute')\n"
        "def wrap(original, *a): return original(*a)\n"
        "ns['private_key'] = wrap\n"
    )

    def write(content=source, path="absent.py", mode="write", result="Wrote 100 chars"):
        return check(
            GuardContext(
                tool_name="write_file",
                tool_args=dict(path=path, content=content, mode=mode),
                tool_result=result,
            )
        )

    assert not write(mode="append")
    assert not write(result="ERROR: failed")
    assert not write(path="notes.md")
    assert not write(source + "def incomplete(")
    assert not write(source.replace("= wrap", "= partial(wrap, original)"))
    verdict = write()
    assert verdict.action == "inject" and "第 3 行" in verdict.message
    assert "hook_globals" in verdict.message and "private_key" not in verdict.message
    assert not write()


def test_graph_query_hint_uses_only_visible_output_and_preserves_exploration(rt):
    check = TrainingRoute(rt).check_post
    assert not check(GuardContext(tool_name="shell", tool_result='{"id":"test","ms":2}'))
    data = '[{"id":"event","ms":2,"after":["ready"]}]'
    result = check(GuardContext(tool_name="read_file", tool_result=data))
    assert result.action == "inject" and "critical_path" in result.message
    assert not check(GuardContext(tool_name="shell", tool_result=data))
    other = TrainingRoute(rt).check_post
    assert not other(GuardContext(tool_name="profile", tool_args={"action": "critical_path"}))
    assert not other(GuardContext(tool_name="read_file", tool_result=data))


def test_peak_query_hint_is_scoped_to_visible_markers_and_preserves_graph_hint(rt):
    check = TrainingRoute(rt).check_post
    marker = '3129:TRAINING_RSI {"device":"d","kind": "peak","source":"a","bytes":9}'
    assert not check(GuardContext(tool_name="shell", tool_args={"command": marker}))
    assert not check(GuardContext(tool_name="shell", tool_result=marker.replace("peak", "update")))
    notice = check(GuardContext(tool_name="read_file", tool_result=marker))
    assert notice.action == "inject" and "compare_id" in notice.message
    assert not check(GuardContext(tool_name="shell", tool_result=marker))
    graph = '[{"id":"event","ms":2,"after":["ready"]}]'
    assert "critical_path" in check(GuardContext(tool_name="shell", tool_result=graph)).message
    other = TrainingRoute(rt).check_post
    args = dict(action="diagnose", id="a", compare_id="b")
    assert not other(GuardContext(tool_name="experiment", tool_args=args, tool_result="{}"))
    assert not other(GuardContext(tool_name="read_file", tool_result=marker))


def test_recover_dropped_transport_without_relaunch(call, rt):
    call("experiment", "acquire", **LEASE)
    command = (
        "from pathlib import Path; Path('only-once').touch(exist_ok=False);print('actual output')"
    )
    # A real Python stdin endpoint with a transport that loses the first response.
    shim = Path.cwd() / "drop.py"
    shim.write_text("""import sys,subprocess
from pathlib import Path
flag=Path('disconnected')
completed=subprocess.run([sys.executable,'-'],input=sys.stdin.buffer.read(),capture_output=True)
if not flag.exists():
    flag.touch()
    sys.exit(255)
sys.stdout.buffer.write(completed.stdout)
""")
    jobs = {
        "a": dict(
            argv=[sys.executable, "-c", command],
            transport=[sys.executable, str(shim), "-"],
            directory=str(Path.cwd() / "real-remote"),
        )
    }
    call("experiment", "submit", jobs=jobs, id="once", purpose="probe", **LEASE)
    state = call("experiment", "wait", id="once", seconds=10)
    assert "observation_lost" in state and "settled" not in state
    call("experiment", "release", error="unsettled", **LEASE)
    call("research", "finish", outcome="complete", summary="test", error="unsettled")
    call("experiment", "collect", id="once")
    assert Path("search/runs/once/a/output.log").read_text() == "actual output\n"
    call("experiment", "release", **LEASE)


def test_disjoint_two_node_submissions_overlap_and_settle_independently(call, tmp_path):
    first, second = [
        dict(owner=pair, devices=[f"{pair}-{i:02}" for i in range(16)])
        for pair in ("first", "second")
    ]
    gate = tmp_path / "allow-first-exit"
    nodes = ("a", "b")
    # Block both endpoints of the first attempt until the second one has settled.
    waiting = """
import sys, time
from pathlib import Path
Path(sys.argv[1]).touch()
deadline = time.monotonic() + 30
while not Path(sys.argv[2]).exists():
    if time.monotonic() >= deadline:
        raise SystemExit(1)
    time.sleep(0.02)
print(sys.argv[3])
"""
    jobs = {
        node: {
            "argv": [
                sys.executable,
                "-c",
                waiting,
                str(tmp_path / node),
                str(gate),
                f"first-{node}",
            ]
        }
        for node in nodes
    }
    call("experiment", "acquire", **first)
    call("experiment", "submit", id="first", jobs=jobs, **first)
    try:
        deadline = time.monotonic() + 10
        while not all((tmp_path / node).exists() for node in nodes):
            assert time.monotonic() < deadline, "first pair did not start"
            time.sleep(0.02)
        call("experiment", "acquire", **second)
        assert call("experiment", "show")["leases"] == [first, second]
        jobs = {node: {"argv": [sys.executable, "-c", f"print('second-{node}')"]} for node in nodes}
        call("experiment", "submit", id="second", jobs=jobs, **second)
        done = call("experiment", "wait", id="second", until_settled=True, seconds=12)
        assert "settled" not in call("experiment", "status", id="first")
        call("experiment", "release", **first, error="unsettled")
        call("experiment", "release", **second)
        assert call("experiment", "show")["leases"] == [first]
    finally:
        gate.touch()
        resumed = call("experiment", "wait", id="first", until_settled=True, seconds=12)
    for name, result in (("first", resumed), ("second", done)):
        receipts = result["settled"]["receipts"]
        assert set(receipts) == set(nodes)
        for node, receipt in receipts.items():
            assert receipt["exit_code"] == 0
            path = Path(receipt["path"])
            assert path == tmp_path / "search" / "runs" / name / node / "exit.json"
            assert path.with_name("output.log").read_text().strip() == f"{name}-{node}"
    call("experiment", "release", **first)
    assert call("experiment", "show")["leases"] == []


@pytest.mark.parametrize("explicit", [False, True])
def test_wait_for_one_endpoint_does_not_settle_or_relaunch_peers(call, rt, explicit):
    call("experiment", "acquire", **LEASE)
    gate = Path.cwd() / "allow-exit"
    jobs = {
        "fast": {
            "argv": [
                sys.executable,
                "-c",
                "print('[rank3]: RuntimeError: ended');raise SystemExit(7)",
            ]
        },
        "peer": {
            "argv": [
                sys.executable,
                "-c",
                f"import os,time\nfor _ in range(200):\n if os.path.exists({str(gate)!r}): break\n time.sleep(.05)",
            ]
        },
    }
    if explicit:
        # A slow first endpoint must not delay the second endpoint's notice.
        jobs = dict(reversed(jobs.items()))
    call("experiment", "submit", id="both", jobs=jobs, **LEASE)
    try:
        call("experiment", "wait", id="both", until_any=["other"], error="named endpoints")
        call(
            "experiment",
            "wait",
            id="both",
            until_any=["fast"],
            until_settled=True,
            error="cannot be combined",
        )
        options = {"until_any": ["fast", "peer"]} if explicit else {}
        early = call("experiment", "wait", id="both", **options, seconds=5)
        if not explicit:
            assert early["observation"] == "partial_failure"
            assert early["newly_failed_endpoints"] == ["fast"]
        assert "settled" not in early
        status = early["endpoint_progress"]
        assert status["missing_receipts"] == ["peer"] and not status["invalid_receipts"]
        assert status["verified_endpoints"]["fast"]["exit_code"] == 7
        assert status["verified_endpoints"]["fast"]["exception_ranks"]["RuntimeError"] == [3]
        assert call("experiment", "status", id="both")["endpoint_progress"] == status
        again = call("experiment", "wait", id="both", seconds=0.04)
        assert "observation" not in again and again["endpoint_progress"] == status
        other = training_tools(ToolRegistry(), rt)
        fresh = json.loads(other.execute("experiment", action="wait", id="both", seconds=1))
        assert fresh["newly_failed_endpoints"] == ["fast"]
        call("experiment", "release", **LEASE, error="unsettled")
        assert not rt.store.history("settled/both")
        deadline = time.monotonic() + 3
        while not rt.store.history("notice/both") and time.monotonic() < deadline:
            time.sleep(0.02)
        [notice] = rt.store.history("notice/both")
        assert notice["data"]["pending_at_notice"] == ["peer"]
        assert notice["data"]["exit_code"] == 7
        assert notice["data"]["endpoint"] == "fast"
        assert "notice/both@1" in rt.shell_wait_update()
        assert not rt.store.history("settled/both")
        path = Path("search/runs/both/fast/output.log")
        original = path.read_bytes()
        path.write_bytes(original + b"extra")
        changed = call("experiment", "status", id="both")["endpoint_progress"]
        assert not changed["verified_endpoints"] and "digest" in changed["invalid_receipts"]["fast"]
        invalid = call("experiment", "wait", id="both", seconds=0.04)
        assert "observation" not in invalid and invalid["endpoint_progress"] == changed
        path.write_bytes(original)
    finally:
        gate.touch()
    final = call("experiment", "wait", id="both", until_settled=True, seconds=10)
    assert final["settled"]["receipts"]["peer"]["exit_code"] == 0
    assert final["settled"]["receipts"]["fast"]["exit_code"] == 7
    assert "endpoint_progress" not in final and len(rt.store.history("attempt/both")) == 1
    call("experiment", "release", **LEASE)


def test_untracked_and_missing_sources(call, rt):
    call("experiment", "probe")
    call(
        "research",
        "candidate",
        id="bad",
        data={"title": "test", "points": ["point/no@1"], "changes": "patch"},
        error="missing reference",
    )
    call(
        "research", "point", id="bad", data={"title": "bad", "evidence": ["some"]}, error="version"
    )
    call("research", "record", kind="comparison", id="fake", data={}, error="measure")
    call("experiment", "acquire", **LEASE)
    call("experiment", "submit", id="failed", jobs={"a": {"argv": ["./unknown-program"]}}, **LEASE)
    result = call("experiment", "wait", id="failed", seconds=10)
    assert result["settled"]["receipts"]["a"]["exit_code"] != 0
    call("measure", "training", experiment="failed", **SETTINGS, error="nonzero")
    assert "失败" in call("report", "generate")["markdown"]
    call("experiment", "release", **LEASE)


def test_pair_check_distinguishes_missing_artifacts_from_changed_digests(call, rt):
    Path("common").write_text("same")
    Path("extra").write_text("one")
    point = call("research", "point", id="p", data={"title": "issue"})["ref"]
    candidate = call(
        "research",
        "candidate",
        id="proposal",
        data=dict(title="proposal", points=[point], changes=["new impl"]),
    )["ref"]
    groups = [[], []]
    for name, arm, impl, extras in [
        ("base", "A", "orig", {"candidate": candidate, "artifacts": ["common", "extra"]}),
        ("b1", "B", "changed", {"candidate": candidate}),
        ("b2", "B", "changed", {"candidate": candidate}),
        ("a2", "A", "orig", {"artifacts": ["common"]}),
    ]:
        launch(call, name, log(implementation=impl), **extras)
        ref = call(
            "measure",
            "training",
            experiment=name,
            **SETTINGS,
            **({} if name == "base" else CONTROL),
        )["ref"]
        groups[int(name.endswith("2"))].append([ref, arm])
    before = rt.store.heads("main")
    call("measure", "pairs", groups=groups, id="x", error="diagnostic_only")
    report = call("measure", "pairs", groups=groups, diagnostic_only=True)
    assert report["groups_in_submission_order"] is True
    reordered = call("measure", "pairs", groups=groups[::-1], diagnostic_only=True)
    assert reordered["groups_in_submission_order"] is False
    assert reordered["selected_submission_order"] == [ref for group in groups for ref, _ in group]
    assert reordered["step_reduction_percent"] == report["step_reduction_percent"]
    assert report["diagnostic_only"] and report["pairs"][0]["shared_candidate"] == candidate
    a = report["binding_checks"][groups[-1][-1][0]]
    assert a["candidate_refs"] == [candidate, None]
    assert a["reference_only"] == ["extra"] and a["shared_artifacts"] == ["common"]
    assert a["changed_artifacts"] == a["implementation_digest_changes"] == []
    assert rt.store.heads("main") == before
    unpaired = call(
        "research",
        "record",
        kind="evidence",
        id="diagnostic",
        data={"summary": "AB/BA"},
        sources=[ref for group in reversed(groups) for ref, _ in group],
    )["measurement_links"]
    assert unpaired["direct_measurements"] == 4 and not unpaired["registrations"]
    first, second, _, last = unpaired["submissions"]
    assert first["candidate"] == second["candidate"] and last["candidate"] is None
    assert (first["artifact_count"], last["artifact_count"]) == (2, 1)
    assert "diagnostic_only=true" in unpaired["pair_check"]
    call("measure", "pairs", groups=groups, diagnostic_only="true", error="boolean")
    call("measure", "training", diagnostic_only=True, error="pairs only")


def test_paired_configuration_checks_keep_arm_and_submission_separate(monkeypatch):
    from types import SimpleNamespace

    from flagscale_agent.react.training import diagnostics, reporting

    candidate = "candidate/combined@1"
    store = SimpleNamespace(
        lookup=lambda ref: {"data": {"jobs": {"n": {}}, "candidate": candidate}}
    )

    def capture(store, run, *, details, argument_tables):
        fields = {"A1": 1, "B1": 4, "B2": 5, "A2": 1}
        t = argument_tables["n"] = diagnostics.arguments.ArgumentTable()
        data = f"--- arguments ---\n  mode ... {fields[run]}\n--- end of arguments ---\n"
        assert b"".join(t.index(data.encode().splitlines(True))) == data.encode()

    monkeypatch.setattr(diagnostics, "inspect_run", capture)
    observations = [
        [dict(id="measurement/" + run + "@1", arm=run[0], attempt=run) for run in group]
        for group in (["A1", "B1"], ["B2", "A2"])
    ]
    ab, ba = reporting._pair_bindings(store, observations)
    assert ab["shared_candidate"] == ba["shared_candidate"] == candidate
    assert ba["bindings"]["A"]["attempt"] == "A2"
    assert ba["bindings"]["B"]["attempt"] == "B2"
    assert not ab["within_arm"]
    for field in [ab, ba, ba["within_arm"]["B"]]:
        assert field["printed_arguments"]["endpoints"]["n"]["changed_lines"] == {
            "mode": {"reference": 2, "observed": 2}
        }
    assert not ba["within_arm"]["A"]["printed_arguments"]["endpoints"]["n"]["changed_lines"]
    assert ba["within_arm"]["B"]["reference"] == "B1"
    assert ba["within_arm"]["B"]["observed"] == "B2"


def test_diagnostic_preview_does_not_publish(call, rt):
    Path("reference").write_text(log())
    Path("trial").write_text(log().replace('"loss": 1}', '"loss": 3}', 1))
    result = call(
        "measure", "preview", log="trial", reference_log="reference", atol=0, rtol=0, **SETTINGS
    )
    assert result["diagnostic_only"] and result["failed_steps"] == [1]
    assert result["scope"]["reference"] == "reference"
    assert not rt.store.heads("main")
    Path("short").write_text(log().splitlines()[-1])
    call("measure", "preview", log="short", error="expected 2", **SETTINGS)
    Path("linked").symlink_to("trial")
    call("measure", "preview", log="linked", error="regular file", **SETTINGS)


def test_scope_separates_window_control_identity_and_logging(call, rt):
    from flagscale_agent.react.training.research_guard import ResearchGuard
    from flagscale_agent.react.training.runtime import preview

    launch(call, "same", log())
    base = call("measure", "training", experiment="same", **SETTINGS)
    other = call(
        "measure", "training", experiment="same", id="full", **dict(SETTINGS, window=[1, 2])
    )
    assert base["scope"]["attempt"] == other["scope"]["attempt"] == "same"
    assert other["scope"]["window"] != base["scope"]["window"]
    settings = dict(reference=base["ref"], window=[1, 2], atol=0, rtol=0)
    call("measure", "verify", observed=other["ref"], error="own reference", **settings)
    launch(call, "moved", log().replace('"init"', '"different"'))
    moved = call(
        "measure",
        "training",
        experiment="moved",
        **SETTINGS,
        **dict(CONTROL, reference=base["ref"]),
    )
    assert moved["scope"]["workload_complete"] and moved["scope"]["initial_id_compared"]
    assert moved["scope"]["mismatched_fields"] == ["initial_id"]
    assert moved["scope"]["failed_steps"] == [1, 2]
    before = rt.store.heads("main")
    guard = rt.research_guard = ResearchGuard(rt, lambda _: None, lambda: "")
    assert "diagnostic_windows" not in guard.packet(before, "finish")["decisions"]
    checked = call("measure", "verify", observed=moved["ref"], **settings)
    assert checked["scope"]["window"] == [2, 2]
    cross = checked["common_window"]
    assert cross["diagnostic_only"] and cross["scope"]["window"] == [1, 2]
    assert cross["scope"]["mismatched_fields"] == ["initial_id"]
    assert cross["reference_performance"]["mean_step_ms"] == 14
    assert cross["observed_performance"]["mean_step_ms"] == 14
    assert cross["timing"]["observed"]["steps_ms"] == [[1, 20], [2, 8]]
    assert cross["timing"]["reference"]["steps_ms"] == [[1, 20], [2, 8]]
    peaks = cross["reported_peak_changes"]["allocator"]
    assert peaks["observed_minus_reference_bytes"] == {"d": 0}
    assert cross["matched_peak_deltas"]["allocator"]["mean_bytes"] == 0
    assert cross["numerical"]["validated_last"] == {"reference": 2, "other": 2}
    assert rt.store.heads("main") == before
    packet = guard.packet(rt.store.heads("main"), "finish")
    [note] = packet["decisions"]["diagnostic_windows"]
    assert note["diagnostic_only"] and note["observed"] == moved["ref"]
    assert note["reference"] == base["ref"] and note["window"] == [1, 2]
    assert note["mismatched_fields"] == ["initial_id"] and note["failed_steps"] == [1, 2]
    assert note["atol"] == note["rtol"] == 0
    assert note["metric"] == "loss" and note["max_error"] == 0
    assert note["out_of_tolerance_steps"] == []
    assert note["observed_mean_ms"] == note["reference_mean_ms"] == 14
    assert note["observed_over_reference"] == 1
    assert note["same_declared_devices"] is True
    assert "updates" not in note
    for ref in (moved["ref"], base["ref"]):
        amended = [dict(r, ref=ref.replace("@1", "@2")) if r["ref"] == ref else r for r in before]
        assert "diagnostic_windows" not in guard.packet(amended, "finish")["decisions"]
    row = next(r for r in rt.store.heads("main") if r["ref"] == moved["ref"])
    assert preview(row)[3]["scope"] == moved["scope"]
    assert "initial_id" in call("report", "generate")["markdown"]
    call("experiment", "release", **LEASE)


def test_alternate_window_preserves_official_control_and_predictors(call, rt):
    from flagscale_agent.react.training.research_guard import ResearchGuard

    launch(call, "base", log())
    call("measure", "training", experiment="base", **SETTINGS)
    launch(call, "trial", log(ms=10))
    trial = call("measure", "training", experiment="trial", **SETTINGS, **CONTROL)
    before = rt.store.heads("main")
    opts = dict(SETTINGS, window=[1, 2])
    conflict = call("measure", "training", experiment="trial", **opts, error="version conflict")
    assert "verify" in conflict and trial["ref"] in conflict and CONTROL["reference"] in conflict
    guard = rt.research_guard = ResearchGuard(rt, lambda _: None, lambda: "")
    diagnostic = call("measure", "verify", observed=trial["ref"], window=[1, 2])
    assert diagnostic["scope"]["window"] == [2, 2]
    alternate = diagnostic["alternate_window"]
    assert alternate["diagnostic_only"] and alternate["scope"]["window"] == [1, 2]
    assert alternate["scope"]["reference"] == CONTROL["reference"]
    assert alternate["performance"]["mean_step_ms"] == 15
    assert alternate["timing"]["observed"]["steps_ms"] == [[1, 20], [2, 10]]
    [summary] = guard.packet(before, "finish")["decisions"]["diagnostic_windows"]
    assert summary["observed_mean_ms"] == 15 and summary["window"] == [1, 2]
    assert summary["observed_device_group"] == trial["device_group"]
    assert "reference" not in summary and "steps_ms" not in summary
    pair = call("measure", "verify", observed=trial["ref"], window=[2, 2], **CONTROL)[
        "common_window"
    ]
    assert pair["timing"]["observed"]["steps_ms"] == [[2, 10]]
    assert pair["timing"]["reference"]["steps_ms"] == [[2, 8]]
    assert pair["timing"]["observed_over_reference"] == 1.25
    call(
        "measure",
        "verify",
        observed=trial["ref"],
        window=[1, 3],
        error="invalid measurement window",
    )
    assert rt.store.heads("main") == before
    replacement = call("measure", "training", experiment="trial", **opts, expected=1)
    assert replacement["ref"] == "measurement/trial@2"
    assert "diagnostic_windows" not in guard.packet(rt.store.heads("main"), "finish")["decisions"]
    assert replacement["superseded_scope"]["reference"] == CONTROL["reference"]
    assert replacement["superseded_scope"]["window"] == [2, 2]
    call("experiment", "release", **LEASE)


def test_reported_peak_changes_do_not_impute_or_match_other_sources():
    from flagscale_agent.react.training.diagnostics import memory

    changes = memory.peak_changes(
        {"allocator": {"a": 100, "b": 20, "ghost": 18}, "other": {"a": 40}},
        {"allocator": {"a": 70, "c": 15, "ghost": 9}},
        ["a", "b", "c"],
        ["a", "b", "c"],
    )
    assert changes["allocator"] == {
        "observed_minus_reference_bytes": {"a": -30},
        "missing_reference": ["c"],
        "missing_observed": ["b"],
        "unmatched_reference": ["b", "ghost"],
        "unmatched_observed": ["c", "ghost"],
    }
    assert changes["other"]["observed_minus_reference_bytes"] == {}
    assert memory.summarize_changes(changes)["other"] == {"matched_devices": 0}


def test_peak_delta_bounds_follow_device_even_when_peak_order_reverses():
    from flagscale_agent.react.training.diagnostics import memory

    changes = memory.peak_changes(
        {"allocator": {"a": 100, "b": 90}},
        {"allocator": {"a": 96, "b": 102}},
        ["a", "b"],
        ["b", "a"],
    )
    assert memory.summarize_changes(changes)["allocator"] == dict(
        matched_devices=2, minimum_bytes=-4, maximum_bytes=12, mean_bytes=4
    )


def test_probe_host_and_container_without_access_to_real_devices(call, tmp_path, monkeypatch):
    for name in ("docker", "nvidia-smi"):
        program = tmp_path / name
        program.write_text('#!/bin/sh\nprintf "%s " "$@"\n')
        program.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    options = [
        "--nvidia",
        "--inside",
        "--container",
        "mine",
        "--samples",
        "2",
        "--interval",
        "0",
        "--extended",
        "--nvlink",
    ]
    data = call("experiment", "probe", id="preflight", options=options)
    [a, b] = data["facts"]["samples"]
    assert "driver_version" in a["devices"]["stdout"]
    assert "exec mine nvidia-smi nvlink -s" in b["inside"]["nvlink"]["stdout"]
    assert a["sampled_ns"] <= b["sampled_ns"]
    assert call("research", "get", ref=data["ref"])["data"]["facts"] == data["facts"]


def test_recover_only_live_leases_for_bound_workspace(call, rt, tmp_path):
    from flagscale_agent.react.training import observer
    from flagscale_agent.react.training.runtime import TrainingRuntime

    assert call("experiment", "show") == {"leases": []}
    assert not (tmp_path / ".flagscale/training-rsi/locks/devices.sqlite").exists()
    observer.lease(tmp_path / "unrelated", ["other"], "hidden", "acquire")
    call("experiment", "acquire", **LEASE)
    assert call("experiment", "show") == {"leases": [LEASE]}
    assert call("experiment", "show", **LEASE) == {"d": "owned"}
    assert call("experiment", "show", devices=["d", "other", "idle"], owner="different") == {
        "d": "same_workspace_other_owner",
        "other": "busy",
        "idle": "free",
    }
    assert call("research", "status")["leases"] == [LEASE]
    resumed = TrainingRuntime(tmp_path / "session")
    from flagscale_agent.react.history import HistoryManager

    history = HistoryManager()
    resumed.deliver(history)
    snapshot = json.loads(history.messages[-1]["content"].split("\n", 1)[1])["snapshot"]
    assert snapshot["leases"] == [LEASE]
    for action in ("show", "release", "acquire"):
        call("experiment", action, devices=["d"], error="owner and devices")
        call("experiment", action, owner="o", error="owner and devices")
    call("experiment", "release", **LEASE)
    assert call("experiment", "show") == {"leases": []}
    assert observer.held_by(tmp_path / "unrelated") == [{"owner": "hidden", "devices": ["other"]}]
    rt.actor = "reader"
    call("experiment", "show", error="coordinator")


def test_transport_identity_checked_before_any_rank_starts(call, rt, tmp_path):
    import socket

    from flagscale_agent.react.training import endpoints

    call("experiment", "acquire", **LEASE)
    jobs = {
        key: dict(
            transport=[sys.executable, "-B", "-"],
            directory=str(tmp_path / key),
            argv=[sys.executable, "-c", "print('executed')"],
            expected_host=socket.gethostname(),
        )
        for key in ("left", "right")
    }
    jobs["right"]["expected_host"] += "-not-this-host"
    call("experiment", "submit", jobs=jobs, id="identity", error="right: expected_host", **LEASE)
    assert not any((tmp_path / key).exists() for key in jobs)
    assert not rt.store.history("attempt/identity")
    for collect in (True, False):
        with pytest.raises(ValueError, match="execution host changed"):
            endpoints.writer.endpoint_request(
                tmp_path / "wrong",
                "identity",
                "right",
                jobs["right"]["argv"],
                collect,
                jobs["right"]["expected_host"],
            )
    assert not (tmp_path / "wrong").exists()
    jobs["right"]["expected_host"] = socket.gethostname()
    call("experiment", "submit", jobs=jobs, id="identity", **LEASE)
    state = call("experiment", "wait", id="identity", seconds=15)
    assert set(state["settled"]["receipts"]) == set(jobs)
    for receipt in state["settled"]["receipts"].values():
        assert receipt["host"] == socket.gethostname() and receipt["exit_code"] == 0
    call("experiment", "release", **LEASE)


def test_lease_access_uses_scoped_tool(rt):
    check = TrainingRoute(rt).check_pre
    db = "~/.flagscale/training-rsi/locks/devices.sqlite"
    for tool, args in [
        ("shell", {"command": f"sqlite3 {db} 'select * from leases'"}),
        ("read_file", {"path": db}),
        ("write_file", {"path": db}),
    ]:
        assert check(GuardContext(tool_name=tool, tool_args=args)).action == "block"
    assert (
        check(GuardContext(tool_name="shell", tool_args={"command": "sqlite3 my-devices.sqlite"}))
        is None
    )


def test_probe_summary_preserves_view_and_failure_and_reads_by_version(call, monkeypatch):
    from flagscale_agent.react.training import native

    def ok(text):
        return {"returncode": 0, "stdout": text, "stderr": ""}

    header = "gpu_uuid, pid, used_gpu_memory [MiB]\n"
    sample = {
        "host": "outer",
        "devices": ok("index, uuid, memory.used [MiB]\n0, card-x, 42 MiB\n"),
        "compute": ok(header + "card-x, 101, 42 MiB\n"),
        "container": ok('{"id":"test","running":true}'),
        "inside": {
            "hostname": ok("inner\n"),
            "devices": ok("index, uuid\n0, card-y\n"),
            "compute": ok(header),
        },
    }
    failure = {
        "host": "outer",
        "devices": ok(""),
        "compute": ok(""),
        "container": {"error": "missing docker"},
    }
    data = {"samples": [sample, failure]}
    monkeypatch.setattr(native, "probe", lambda args, env: data)
    result = call("experiment", "probe", id="two", view="summary")
    good, bad = result["samples"]
    assert good["probe_endpoint"]["processes"][0]["pid"] == "101"
    assert good["inside"]["processes"] == [] and good["inside"]["hostname"] == "inner"
    assert good["uuid_difference"] == {"endpoint_only": ["card-x"], "inside_only": ["card-y"]}
    assert bad["inside"] is None and bad["probe_endpoint"]["processes"] is None
    assert bad["probe_endpoint"]["errors"]["container"] == "missing docker"
    assert "compute" in bad["probe_endpoint"]["errors"]
    monkeypatch.setattr(native, "probe", lambda *_: pytest.fail("inspect must not execute a probe"))
    assert call("experiment", "inspect", ref=result["ref"]) == result
    assert call("experiment", "inspect", ref=result["ref"], view="raw")["facts"] == data
    assert (
        call("experiment", "inspect", ref=result["ref"], path=["samples", 0, "compute"])["facts"]
        == sample["compute"]
    )
    call("experiment", "inspect", ref="probe/two", error="exact")
    call("experiment", "inspect", ref=result["ref"], path=["samples", -1], error="indices")


def test_replay_observed_tool_misuse(call, monkeypatch):
    from datetime import datetime

    from flagscale_agent.react.training import native

    stamp = 1798132017000000000
    facts = {"host": "host", "sampled_ns": stamp, "container": {"error": "unavailable"}}
    monkeypatch.setattr(native, "probe", lambda *args: facts)
    result = call("experiment", "probe", id="read-only", view="summary", options=["--inside"])
    observed = result["samples"][0]["probe_endpoint"]
    assert observed["processes"] is None and observed["device_query"] == "not_requested"
    assert datetime.fromisoformat(observed["sampled_at"]).timestamp() == stamp // 1_000_000_000
    call("experiment", "inspect", ref=result["ref"], path=["devices"], error="--nvidia")
    call("experiment", "inspect", ref=result["ref"], path=["facts"], error="inside facts")
    note = call(
        "research",
        "checkpoint",
        summary="read next source",
        sources=[result["ref"]],
        _override_reason="provider metadata",
    )
    assert "provider metadata" not in str(call("research", "get", ref=note["ref"]))
    assert call("experiment", "show", _override_reason="metadata") == {"leases": []}


def test_point_can_link_both_observations_and_other_sources(call):
    problem = call(
        "research",
        "point",
        id="gap",
        data={"title": "consumer blocked", "evidence": ["trace.md"]},
        error="data.evidence",
    )
    assert "Record raw observations" in problem
    raw = call("research", "record", kind="evidence", id="events", data={"report": "trace.md"})
    other = call(
        "research", "record", kind="evidence", id="other", data={"summary": "different view"}
    )
    item = call(
        "research",
        "point",
        id="gap",
        data={"title": "consumer blocked", "evidence": [raw["ref"]]},
        sources=[other["ref"]],
    )
    stored = call("research", "get", ref=item["ref"])
    assert set(stored["links"]["input"]) == {raw["ref"], other["ref"]}


def test_helper_catalog_reads_source_without_importing_or_staging(call, rt, tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    from flagscale_agent.react.training import helpers

    catalog = call("research", "helpers")
    for module in ("measurement/batch_identity.py", "measurement/parameter_identity.py"):
        assert module in catalog["modules"]
        detail = call("research", "helpers", module=module)
        assert detail["sha256"] == hashlib.sha256(Path(detail["path"]).read_bytes()).hexdigest()
        assert detail["api"] and detail["standalone_import"] == "import " + Path(module).stem
    root = tmp_path / "installed"
    area = root / "tools"
    area.mkdir(parents=True)
    (area / "test.py").write_text(
        "raise RuntimeError('must not execute')\ndef hook(x: int) -> int: return x"
    )
    (area / "linked.py").symlink_to(area / "test.py")
    monkeypatch.setattr(helpers, "import_module", lambda _: SimpleNamespace(__path__=[root]))
    assert list(call("research", "helpers")["modules"]) == ["tools/test.py"]
    assert (
        call("research", "helpers", module="tools/test.py")["api"][0]["signature"]
        == "hook(x: int) -> int"
    )
    assert call("research", "helpers", module="test") == call(
        "research", "helpers", module="tools/test.py"
    )
    (root / "other").mkdir()
    (root / "other" / "test.py").write_text("def other(): pass")
    call("research", "helpers", module="test", error="ambiguous")
    assert call("research", "helpers", module="other/test.py")["api"][0]["signature"] == "other()"
    for module in ("../tools/test.py", "tools/linked.py", str(area / "test.py")):
        call("research", "helpers", module=module, error="relative module")
    assert not rt.store.heads("main")


def test_stage_publishes_original_files_for_direct_import(call, rt):
    import hashlib
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    modules = ["measurement/batch_identity.py", "measurement/observations.py"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda i: call("research", "stage", directory="search", modules=modules[::i]),
                [1, -1, 1, -1],
            )
        )
    first = results[0]
    assert all(r == first for r in results)
    names = [Path(module).stem for module in modules]
    assert call("research", "stage", directory="search", modules=names) == first
    directory = Path(first["directory"])
    assert directory.parent == rt.store.root / "search"
    for module in modules:
        detail = call("research", "helpers", module=module)
        item = first["modules"][module]
        path = directory / item["filename"]
        assert item["sha256"] == detail["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert item["bytes"] == path.stat().st_size
        assert str(path.relative_to(rt.store.root)) in first["artifacts"]
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "from pathlib import Path\nimport batch_identity, observations\n"
            "for m in batch_identity, observations: assert Path(m.__file__).parent == Path.cwd()",
        ],
        check=True,
        cwd=directory,
    )
    path.write_text("# changed")
    call("research", "stage", directory="search", modules=modules, error="differs")
    assert path.read_text() == "# changed"
    assert not rt.store.heads("main")


def test_stage_uses_only_installed_sources_and_delegated_workspace(call, rt, monkeypatch):
    from types import SimpleNamespace

    root = rt.store.root
    own = root / "search" / "own"
    own.mkdir()
    (root / "alias").symlink_to(own, target_is_directory=True)
    module = "measurement/batch_identity.py"
    for dest in (root, root.parent, root / "alias", root / "search" / ".." / "search"):
        call("research", "stage", modules=[module], directory=str(dest), error="workspace")
    for bad in (
        [],
        [module, "../other.py"],
        [module, module],
        [module, "batch_identity"],
        ["unlisted.py"],
    ):
        call("research", "stage", modules=bad, directory="search/own", error="module")
    assert not list(own.iterdir())
    rt.actor = "worker"
    monkeypatch.setattr(rt.ledger, "get", lambda _: None)
    call("research", "stage", modules=[module], directory="search/own", error="writable")
    task = SimpleNamespace(contract=SimpleNamespace(constraints={"writable": [str(own)]}))
    monkeypatch.setattr(rt.ledger, "get", lambda _: task)
    call("research", "stage", modules=[module], directory="search", error="writable")
    output = call("research", "stage", modules=[module], directory="search/own")
    assert Path(output["directory"]).parent == own


def test_missing_observations_stay_on_the_right_side_in_views_and_reports(call, rt):
    from flagscale_agent.react.training.runtime import handoff_records, preview

    launch(call, "base", log().replace('"reported_tokens": 4, ', ""))
    base = call("measure", "training", experiment="base", **SETTINGS)
    assert base["scope"]["missing"] == ["reported_tokens"]
    assert "reference_missing" not in base["scope"]
    helpers = call(**base["collection_help"]["read_only_query"])
    assert "BatchCapture" in str(helpers)
    launch(call, "trial", log())
    trial = call("measure", "training", experiment="trial", **SETTINGS, **CONTROL)
    assert not trial["workload_complete"]
    assert trial["scope"]["reference_missing"] == ["reported_tokens"]
    assert "missing" not in trial["scope"]
    row = rt.store.lookup(trial["ref"])
    assert preview(row)[3]["scope"] == trial["scope"]
    assert "collection_help" not in row["data"]
    launch(call, "other", log())
    complete = call("measure", "training", experiment="other", **SETTINGS)
    assert complete["workload_complete"] and "collection_help" not in complete
    windows = handoff_records(rt.store.heads("main"))["measurement_windows"]
    assert windows[base["ref"]]["missing"] == windows[trial["ref"]]["reference_missing"]
    md = call("report", "generate")["markdown"]
    assert "本次缺少工作量证据" in md and "参考侧缺少工作量证据" in md
    call("experiment", "release", **LEASE)


def test_unobserved_or_conflicting_loss_denominator(call):
    # Old observations copied the input mask into loss_mask_id.
    path = Path("search/raw.log")
    path.write_text(log().replace('"reported_tokens": 4, ', ""))
    r = call("measure", "preview", log=str(path), **SETTINGS)
    assert r["evidence"]["missing"] == ["reported_tokens"]
    assert "tokens_s" not in r["performance"] and not r["workload_complete"]
    assert r["performance"]["positions_s"] == 500
    path.write_text(log().replace('"reported_tokens": 4', '"reported_tokens": 3', 1))
    call("measure", "preview", log=str(path), error="iteration 1: loss token count", **SETTINGS)


def test_measure_batch_distinguishes_inputs_and_actual_loss(call):
    row = dict(sample_id="s", mask_id="position", loss_mask_id="input", tokens=2, positions=3)
    data = dict(dp=1, micro_batch=1, micro_batches=1, replicas=[[0, [row]]])
    path = Path("search/rows.json")
    path.write_text(json.dumps(data))
    r = call("measure", "batch", input=str(path))
    assert r["loss"] is None and "loss_mask_id" not in r["fields"]
    assert "tokens" not in r["fields"] and "reported_tokens" not in r["fields"]
    data["losses"] = [
        [
            0,
            [
                dict(
                    rows=[dict(row, loss_mask_id="actual", tokens=1)],
                    mask_tokens=1,
                    reported_tokens=1,
                )
            ],
        ]
    ]
    path.write_text(json.dumps(data))
    r = call("measure", "batch", input=str(path))
    assert r["changed_rows"] == [0] and r["fields"]["reported_tokens"] == 1
    assert r["fields"]["tokens"] == 1 and r["fields"]["loss_mask_id"] == r["loss"]["loss_mask_id"]
    assert r["input_mask"]["loss_mask_id"] != r["loss"]["loss_mask_id"]


def test_native_argument_errors_list_all_required_inputs(call):
    call("measure", "preview", log="not-read", error="adapter, total, window")
    call(
        "measure",
        "training",
        reference="measurement/x@1",
        error="experiment, endpoint, adapter, total, window, atol, rtol",
    )
    call("experiment", "submit", id="r", error="owner, devices, jobs")
    call("research", "record", kind="evidence", error="id, data")
    call(
        "research",
        "record",
        kind="evidence",
        id="e",
        data={"summary": "probe"},
        sources=["search/example.log"],
        error="data.file",
    )


def test_preview_records_loaded_parser_version(call, monkeypatch):
    from flagscale_agent.react.training import measurements

    path = Path("search/raw.log")
    path.write_text(log())
    first = call("measure", "preview", log=str(path), **SETTINGS)
    replacement = Path("search/new-version.py")
    replacement.write_text("# source changed while process was running")
    monkeypatch.setattr(measurements.observations, "__file__", str(replacement))
    second = call("measure", "preview", log=str(path), **SETTINGS)
    assert first["parser"] == second["parser"]
    assert second["parser"]["observations"] != measurements.fingerprint(replacement)
    assert "measurements" in first["parser"]


def test_implementation_scan_never_imports_source(call, tmp_path):
    p = tmp_path / "search" / "hook.py"
    p.write_text("raise RuntimeError('must not execute')\ndef hook(): pass\nhook()\n")
    before = call("measure", "implementation", input="search/hook.py", symbols=["hook"])
    assert before["possible_calls"] == {"hook": [3]}
    p.write_text("def hook(): pass\n")
    after = call("measure", "implementation", input="search/hook.py", symbols=["hook"])
    assert before["sha256"] != after["sha256"] and after["possible_calls"] == {"hook": []}
    (p.parent / "link.py").symlink_to(p)
    call("measure", "implementation", input="search/link.py", error="workspace")


def test_board_links_worker_evidence_and_propagates_revisions(call, rt):
    rt.store.record("main", "delegation", "job", {"role": "attribution", "issue": "x"})
    result = rt.store.record(
        "runtime",
        "worker",
        "job",
        {"status": "DONE", "output": "search/worker/report.md"},
        sources=["delegation/job@1"],
    )
    evidence = call(
        "research",
        "record",
        kind="evidence",
        id="x",
        data={"report": "search/profile.md"},
        sources=[result],
    )["ref"]
    point = call("research", "point", id="p", data={"title": "mechanism", "evidence": [evidence]})[
        "ref"
    ]
    call(
        "research",
        "candidate",
        id="c",
        data={"title": "try", "changes": "kernel", "points": [point]},
    )
    first = call("research", "board")
    assert first["worker"][0]["output"] == "search/worker/report.md"
    assert first["worker"][0]["role"] == "attribution"
    assert first["worker"][0]["used_by"] == [evidence]
    assert first["evidence"][0]["used_by"] == [point]
    assert "upstream_changes" not in first["candidate"][0]
    second = call(
        "research",
        "record",
        kind="evidence",
        id="x",
        expected=1,
        data={"file": "search/corrected.json"},
        sources=[result],
    )["ref"]
    board = call("research", "board")
    assert board["evidence"][0]["file"] == "search/corrected.json"
    assert board["point"][0]["older_inputs"] == [evidence]
    assert board["candidate"][0]["upstream_changes"] == {evidence: second}
    assert "needs_recompute" not in board["candidate"][0]
    assert board["candidate"][0]["sources"] == [point]


def test_nested_evidence_sources_link_versions_and_identify_old_unlinked_rows(call, rt):
    old = call("research", "record", kind="evidence", id="first", data={"summary": "v1"})["ref"]
    other = call("research", "record", kind="evidence", id="other", data={"summary": "v1"})["ref"]
    data = {"sources": [old, old, "file.txt", {"log": "raw.log"}], "note": "result"}
    legacy = rt.store.record("main", "evidence", "legacy", data)
    record = call("research", "record", kind="evidence", id="outcome", sources=[other], data=data)
    assert record["linked_sources"] == [other, old]
    assert call("research", "get", ref=record["ref"])["data"] == data
    assert call("research", "related", ref=old)["used_by"] == [record["ref"]]
    updated = call(
        "research", "record", kind="evidence", id="first", expected=1, data={"summary": "v2"}
    )["ref"]
    board = {r["ref"]: r for r in call("research", "board")["evidence"]}
    assert board[record["ref"]]["upstream_changes"] == {old: updated}
    assert board[legacy]["unlinked_sources"] == [old] and not board[legacy]["sources"]
    free = call("research", "record", kind="evidence", id="files", data={"sources": ["a.log"]})
    assert free["warnings"] and free["linked_sources"] == []
    assert free["measurement_links"] == {"direct_measurements": 0, "cited_comparisons": []}
    call(
        "research",
        "record",
        kind="evidence",
        id="bad",
        data={"sources": ["measurement/missing@2"]},
        error="missing reference",
    )


def test_board_binds_measurement_aliases_to_their_actual_attempt(call, rt):
    for key in ("first", "second"):
        rt.store.record("main", "attempt", key, {})
    for alias in ("short", "second"):
        rt.store.record(
            "main", "measurement", alias, {"attempt": "first"}, sources=["attempt/first@1"]
        )
    a, b = call("research", "board")["attempt"]
    assert a["measurements"] == ["measurement/short@1", "measurement/second@1"]
    assert "measurement" not in a
    assert "measurement" not in b and "measurements" not in b


def test_explicit_run_read_rechecks_receipts_and_only_current_visible_measurements(call, rt):
    launch(call, "sample", log())
    args = dict(experiment="sample", id="alias", **SETTINGS)
    first = call("measure", "training", **args)["ref"]
    updated = call("measure", "training", **args, expected=1)["ref"]
    before = rt.store.heads(rt.issue)
    raw = call("research", "get", ref="attempt/sample@1", ledger_only=True)
    assert raw == call("research", "get", ref="attempt/sample@1", raw=True)
    assert raw.pop("read_scope") == "ledger_only"
    call(
        "research",
        "get",
        ref="attempt/sample@1",
        raw=True,
        ledger_only=False,
        error="single boolean",
    )
    assert "run_facts" not in raw
    item = call("research", "get", ref="attempt/sample")
    facts = item.pop("run_facts")
    assert item == raw
    assert facts == call("research", "read", ref="settled/sample")["run_facts"]
    assert rt.store.heads(rt.issue) == before
    assert not rt.store.run_refs("unrelated", "sample")
    assert set(facts["measurements"]) == {updated} and first != updated
    result = facts["measurements"][updated]
    assert result["recomputed"] and result["value"] == 8
    assert result["scope"]["window"] == [2, 2]
    assert result["read_only_query"]["observed"] == updated
    assert facts["endpoints"]["a"]["last_update_event"]["iteration"] == 2
    assert call(**facts["read_only_query"])["verified"] == facts["verified"]
    Path("search/runs/sample/a/output.log").write_text("changed")
    after = call("research", "read", ref="attempt/sample")
    assert "digest" in after["run_facts"]["unverified"]
    assert "measurements" not in after["run_facts"]
    assert after["data"] == raw["data"]
    call("experiment", "release", **LEASE)


def test_explicit_run_read_exposes_timer_route_and_no_formal_measurement(call):
    text = (
        " iteration 1/1 | elapsed time per iteration (ms): 2.0 |\n"
        "max time across ranks (ms):\n    forward ....: 1.0"
    )
    launch(call, "t", text, purpose="diagnostic")
    facts = call("research", "get", ref="attempt/t")["run_facts"]
    assert "measurements" not in facts
    node = facts["endpoints"]["a"]
    timer = call(**node["read_only_queries"]["timers"], window=[1, 1])
    assert timer["sha256"] == node["output_sha256"]
    assert timer["mean_of_reported_max_ms"] == {"forward": 1.0}
    single = call("measure", "timers", log="search/runs/t/b/output.log", window=[1, 1])
    assert not single["tables"]
    scope = single["query_scope"]
    assert scope["unchecked_endpoints"] == ["a"] and not scope["other_logs_checked"]
    both = call(**scope["read_only_query"])
    assert both["all_logs_verified"] and both["header_counts"] == {"a": 1, "b": 0}
    assert both["selected_table_counts"] == {"a": 1, "b": 0}
    assert both["endpoints"]["a"]["mean_of_reported_max_ms"] == {"forward": 1.0}
    note = call(
        "research",
        "record",
        kind="evidence",
        id="timing",
        data={"summary": "draft"},
        sources=["attempt/t@1", "settled/t@1"],
    )["ref"]
    assert "timer_coverage" not in call("research", "get", ref=note, ledger_only=True)
    detected = call("research", "read", ref=note)["timer_coverage"]["t"]
    assert detected["all_logs_verified"] and detected["selected_table_counts"] == {"a": 1, "b": 0}
    assert "endpoints" not in detected
    assert call(**detected["read_only_query"])["header_counts"] == both["header_counts"]
    later = call("measure", "timers", experiment="t", window=[2, 2])
    assert later["header_counts"] == both["header_counts"]
    assert later["selected_table_counts"] == {"a": 0, "b": 0}
    call("measure", "timers", experiment="t", log="x", error="exactly one")
    call("measure", "timers", experiment="t", window=[2, 1], error="window")
    Path("search/runs/t/a/output.log").write_text("no table")
    failed = call(**scope["read_only_query"])
    assert not failed["all_logs_verified"] and "digest" in failed["unverified_endpoints"]["a"]
    assert failed["header_counts"] == {"b": 0}
    broken = call("research", "get", ref=note)["timer_coverage"]["t"]
    assert broken["header_counts"] == {"b": 0} and not broken["all_logs_verified"]
    call("research", "record", kind="evidence", id="timing", data={}, expected=1)
    assert "timer_coverage" not in call("research", "get", ref=note)
    Path("search/runs/t/b/exit.json").unlink()
    missing = call(**scope["read_only_query"])
    assert set(missing["unverified_endpoints"]) == {"a", "b"}
    assert missing["header_counts"] == {}
    call("research", "checkpoint", summary="note", outcome="paused", error="Omit outcome")
    call("experiment", "release", **LEASE)


def test_all_timer_logs_verified_empty_is_distinct_from_missing(call):
    launch(call, "empty", "no timer headers", purpose="diagnostic")
    result = call("measure", "timers", experiment="empty")
    assert result["all_logs_verified"] and result["header_counts"] == {"a": 0, "b": 0}
    assert not result["unverified_endpoints"]
    call("experiment", "release", **LEASE)


def test_prediction_ranges_and_descriptive_estimates_are_distinct(call):
    from flagscale_agent.react.training.store import objects

    raw = {"prediction": {"peakA": "65-67.5 GiB", "peakB": "53.5-56 GiB"}}
    free = call("research", "record", kind="prediction", id="raw", data=raw)["ref"]
    assert call("research", "get", ref=free)["data"] == raw
    with pytest.raises(ValueError, match="prediction/id@version"):
        objects.references("attempt", raw)
    assert objects.references("prediction", {"prediction": free}) == [free]
    modeled = call(
        "research",
        "record",
        kind="prediction",
        id="cost",
        data={
            "window": [2, 2],
            "metrics": {
                "mean_step_ms": {"lower": 7, "upper": 9},
                "peak_bytes": {"allocator": {"d": {"lower": 100, "upper": 200}}},
            },
        },
    )["ref"]
    launch(call, "r", log(), prediction=modeled)
    measured = call("measure", "training", experiment="r", **SETTINGS)["ref"]
    call("measure", "residual", observed=measured, forecast=free, error="data.metrics")
    r = call("measure", "residual", observed=measured, forecast=modeled)
    assert r["bound_before_intent"]
    step, memory = r["differences"]
    assert step["within_interval"] and step["residual_interval"] == {"lower": -1, "upper": 1}
    assert not memory["within_interval"] and memory["distance"] == 20
    assert memory["residual_interval"] == {"lower": 20, "upper": 120}
    call("experiment", "release", **LEASE)


def test_prediction_interval_validation(module):
    compare = module("residuals").compare
    for lo, hi in ((5, 4), (float("nan"), 8), (1, float("inf")), (True, 2)):
        with pytest.raises(ValueError, match="ordered finite"):
            compare({"x": {"lower": lo, "upper": hi}}, {"x": 1})
    diff = compare({"x": {"lower": 4, "upper": 7}}, {"x": 3})["differences"][0]
    assert diff["residual_interval"] == {"lower": -4, "upper": -1}
    assert diff["distance"] == 1 and not diff["within_interval"]


def test_peak_projection_uses_only_the_named_observed_participants():
    from flagscale_agent.react.training.measurements import RESIDUALS

    observed, devices = dict(a=100, b=200, other=800), ["a", "b", "c"]
    selected = RESIDUALS.project_peaks(observed, devices, by_device_delta_bytes={"b": -12})
    assert selected == dict(
        predicted={"b": 188},
        missing_observations=["c"],
        outside_participants=["other"],
        without_delta=["a"],
    )
    assert RESIDUALS.project_peaks(observed, devices, all_observed_delta_bytes=0)["predicted"] == {
        "a": 100,
        "b": 200,
    }
    for spec in (
        dict(by_device_delta_bytes={"c": 0}),
        dict(by_device_delta_bytes={"other": 0}),
        dict(all_observed_delta_bytes=-101),
        dict(all_observed_delta_bytes=0.1),
        dict(all_observed_delta_bytes=True),
        dict(all_observed_delta_bytes={"lower": 1, "upper": 0}),
        dict(all_observed_delta_bytes=1, by_device_delta_bytes={"b": 5}),
    ):
        with pytest.raises(ValueError):
            RESIDUALS.project_peaks(observed, devices, **spec)


@pytest.mark.parametrize("nested", [False, True])
def test_peak_projection_is_bound_as_a_prediction_and_keeps_the_reference(call, rt, nested):
    launch(call, "origin", log())
    ref = call("measure", "training", experiment="origin", **SETTINGS)["ref"]
    spec = dict(
        reference=ref, source="allocator", all_observed_delta_bytes={"lower": -20, "upper": -10}
    )
    settings = dict(id="shift", kind="prediction")
    data = dict(window=[2, 2], metrics={"mean_step_ms": 8})
    for change, body, error in (
        ({"source": "wrong"}, data, "peak source"),
        ({}, dict(data, window=[1, 2]), "matching windows"),
        ({}, dict(data, metrics={"peak_bytes": {}}), "overwrite"),
    ):
        call(
            "research",
            "record",
            data=body,
            peak_projection={**spec, **change},
            error=error,
            **settings,
        )
    call(
        "research",
        "record",
        data=dict(data, peak_projection=spec),
        peak_projection=spec,
        error="once",
        **settings,
    )
    args = (
        dict(data=dict(data, peak_projection=spec))
        if nested
        else dict(data=data, peak_projection=spec)
    )
    response = call("research", "record", **args, **settings)
    assert ("peak_projection" in args["data"]) == nested
    estimate = response["ref"]
    assert response["peak_projection"]["predicted"] == {"d": {"lower": 200, "upper": 210}}
    saved = rt.store.lookup(estimate)
    assert ref in saved["links"]["input"]
    assert saved["data"]["peak_basis"]["reference"] == ref
    assert saved["data"]["metrics"]["mean_step_ms"] == 8 and "peak_bytes" not in data["metrics"]
    launch(call, "next", log(), prediction=estimate)
    trial = call("measure", "training", experiment="next", **SETTINGS)
    feedback = trial["bound_forecasts"][estimate]["differences"]
    peak = next(i for i in feedback if i["path"] == ["peak_bytes", "allocator", "d"])
    assert peak["residual_interval"] == {"lower": 10, "upper": 20}
    call("experiment", "release", **LEASE)
    Path("search/runs/origin/a/output.log").write_text(log(ms=20))
    call(
        "research",
        "record",
        data=data,
        id="retry",
        kind="prediction",
        peak_projection=spec,
        error="log digest",
    )
    assert not rt.store.history("prediction/retry")


def test_forecast_feedback_preserves_intent_and_descriptive_estimates(call, rt):
    raw = dict(window=[2, 2], expected_step_ms="5-10 (rough)")
    saved = call("research", "record", kind="prediction", id="free", data=raw)
    assert "data.metrics.mean_step_ms" in " ".join(saved["warnings"])
    launch(call, "text", log(), prediction=saved["ref"])
    newer = call(
        "research",
        "record",
        kind="prediction",
        id="free",
        expected=1,
        data=dict(window=[2, 2], metrics=dict(mean_step_ms=7)),
    )
    result = call("measure", "training", experiment="text", **SETTINGS)
    bound = result["bound_forecasts"]
    assert list(bound) == [saved["ref"]] and "query" not in bound[saved["ref"]]
    assert call("research", "get", ref=saved["ref"])["data"] == raw
    revised = call("measure", "residual", forecast=newer["ref"], observed=result["ref"])
    assert not revised["bound_before_intent"]

    aggregate = dict(mean_step_ms={"lower": 7, "upper": 9}, peak_bytes={"lower": 190, "upper": 210})
    other = call(
        "research",
        "record",
        kind="prediction",
        id="mixed",
        data=dict(window=[1, 2], metrics=aggregate),
    )
    assert "source" in other["warnings"][0] and "device" in other["warnings"][0]
    launch(call, "trial", log(), prediction=other["ref"])
    measured = call("measure", "training", experiment="trial", **SETTINGS)
    check = measured["bound_forecasts"][other["ref"]]
    assert check["matched_metrics"] == [] and "query" not in check
    assert "prediction [1, 2], measurement [2, 2]" in " ".join(check["warnings"])
    full = call(
        "measure", "training", experiment="trial", id="full", **dict(SETTINGS, window=[1, 2])
    )
    check = full["bound_forecasts"][other["ref"]]
    assert check["matched_metrics"] == ["mean_step_ms"]
    diff = call(**check["query"])
    assert diff["bound_before_intent"] and "peak_bytes" in diff["excluded_metrics"]
    assert [d["path"] for d in diff["differences"]] == [["mean_step_ms"]]
    before = rt.store.heads("main")
    for item in (measured, full, result):
        saved = call("research", "read", ref=item["ref"])
        assert call(**saved["read_only_query"]) == item
    assert rt.store.heads("main") == before
    assert check["differences"] == diff["differences"]
    call("experiment", "release", **LEASE)


def test_probe_change_distinguishes_missing_observations_and_handoffs(call, rt, monkeypatch):
    from flagscale_agent.react.training import native

    def ok(s):
        return dict(returncode=0, stdout=s)

    def sample(pid, size=10):
        return dict(
            host="host",
            devices=ok("uuid, memory.used [MiB]\nx, 20 MiB\n"),
            compute=ok(
                "gpu_uuid, pid, used_gpu_memory [MiB]\n"
                + (f"x, {pid}, {size} MiB\n" if pid else "")
            ),
            container=ok('{"id":"test","running":true}'),
            inside={"devices": ok("uuid\nx\n"), "compute": ok("gpu_uuid, pid\n")},
        )

    options = dict(view="summary", watch={"samples": 4, "interval": 0}, options=["--nvidia"])
    failed = dict(sample(201), compute=ok(""))
    stream = iter(
        [
            sample(201),
            sample(201, 40),
            sample(202),
            sample(202),
            failed,
            sample(None),
            sample(None),
            sample(None),
            sample(None),
        ]
    )
    monkeypatch.setattr(native, "probe", lambda *_: next(stream))
    changed = call("experiment", "probe", id="wait", **options)
    assert changed["watch"]["event"] == "changed"
    assert changed["observed"] == 3 and len(changed["samples"]) == 2
    assert changed["samples"][-1]["probe_endpoint"]["processes"][0]["pid"] == "202"
    assert changed["samples"][-1]["inside"]["processes"] == []
    assert call("experiment", "inspect", ref=changed["ref"]) == changed
    assert call("experiment", "inspect", ref=changed["ref"], path=["samples", 1])[
        "facts"
    ] == sample(201, 40)
    missing = call("experiment", "probe", **options)
    assert missing["watch"]["event"] == "unknown"
    assert missing["samples"][-1]["probe_endpoint"]["processes"] is None
    same = call("experiment", "probe", **options)
    assert same["watch"]["event"] == "unchanged" and same["observed"] == 4
    monkeypatch.setattr(rt, "interrupted", lambda: True)
    interrupted = call("experiment", "probe", **options)
    assert interrupted["watch"]["event"] == "interrupted" and not interrupted["samples"]
    call("experiment", "probe", watch={"samples": 4}, error="interval")


def test_memory_table_matches_device_identity_not_index(module):
    summary = module("probe_view").summarize

    def devices(rows):
        return dict(returncode=0, stdout="index, uuid, memory.used [MiB]\n" + rows)

    row = dict(
        host="outer",
        devices=devices("0, b, 72 MiB\n1, a, 0 MiB\n"),
        container={"returncode": 0, "stdout": "{}"},
        inside=dict(devices=devices("0, a, 3 MiB\n1, b, 70 MiB\n2, other, [N/A]\n")),
    )
    assert summary(row)[0]["memory_used_mib"] == {
        "a": dict(probe_endpoint=0, inside=3),
        "b": dict(probe_endpoint=72, inside=70),
        "other": dict(probe_endpoint=None, inside=None),
    }
    del row["inside"]
    assert summary(row)[0]["memory_used_mib"]["b"] == dict(probe_endpoint=72, inside=None)


def test_forecast_warnings_preserve_unmatched_estimates_and_units(call):
    call("experiment", "acquire", **LEASE)
    data = dict(
        metric="peak_bytes",
        unit="ms",
        window=[1, 10],
        metrics={"peak_bytes": {"allocator": {"per_gpu_gib": {"lower": 63.5, "upper": 66}}}},
    )
    result = call("research", "record", kind="prediction", id="p", data=data)
    assert "bytes" in result["warnings"][0] and "per_gpu_gib" in result["warnings"][1]
    assert call("research", "get", ref=result["ref"])["data"] == data
    corrected = dict(data, unit="bytes", metrics={"peak_bytes": {"allocator": {"d": 250}}})
    revised = call("research", "record", kind="prediction", id="p", expected=1, data=corrected)
    assert revised == {"ref": "prediction/p@2"}
    call("experiment", "release", **LEASE)


def test_direct_watchdog_reports_keep_group_rank_and_sequence_separate():
    from io import BytesIO

    from flagscale_agent.react.training.diagnostics import failure

    def notice(group, local, op):
        return (
            f"[E1225 04:39:33 ProcessGroupNCCL.cpp:741] [PG GUID {group}(EXPERT) Rank {local}] "
            "Watchdog caught collective operation timeout: WorkNCCL("
            f"SeqNum=137, OpType={op}, NumelIn=256, NumelOut=4096, Timeout(ms)=600000) "
            "ran for 600040 milliseconds before timing out.\n"
        )

    text = (
        "[rank12]:"
        + notice(16, 4, "_ALLGATHER_BASE")
        + "[rank10]:"
        + notice(16, 2, "_ALLGATHER_BASE").replace("NumelIn=256", "NumelIn=512")
        + notice(99, 0, "ALLREDUCE")
        + "[rank12]:[E1225] Received a dump signal due to a collective timeout\n"
        + "Traceback: "
        + notice(16, 4, "_ALLGATHER_BASE")
    )
    result = failure.scan(BytesIO(text.encode()), details=False)
    assert result["signal_lines"] == {"collective_timeout": 3}
    first, other = result["collective_timeouts"]
    assert first["group_guid"] == 16 and first["operation"] == "_ALLGATHER_BASE"
    assert first["sequence"] == other["sequence"] == 137 and other["group_guid"] == 99
    assert first["reports"][0] == dict(
        line=1, rank=12, group_rank=4, numel_in=256, numel_out=4096, elapsed_ms=600040
    )
    assert first["reports"][1]["numel_in"] == 512
    assert other["reports"][0]["rank"] is None
    assert not result["exception_ranks"]
    labelled, unknown = failure.watchdog_coverage({"node": result})
    assert "world_size" not in labelled and labelled["counted_world_ranks"] == [10, 12]
    assert labelled["observed_numel_in"] == 768 and labelled["observed_numel_out"] == 8192
    assert unknown["observed_numel_out"] is None and unknown["unlabelled_reports"] == 1


def test_watchdog_coverage_never_imputes_peer_volume_or_membership():
    from flagscale_agent.react.training.diagnostics import failure

    def endpoint(ranks):
        return {
            "collective_timeouts": [
                dict(
                    group_guid=42,
                    group_name="EXPERT",
                    sequence=123,
                    operation="ALLTOALL_BASE",
                    timeout_ms=600000,
                    reports=[
                        dict(rank=i, group_rank=i, numel_in=241 + 2 * i, numel_out=256)
                        for i in ranks
                    ],
                )
            ]
        }

    nodes = {"n0": endpoint(range(8))}

    def summary():
        return failure.watchdog_coverage(nodes, set(range(16)))[0]

    half = summary()
    assert half["world_size"] == 16 and half["world_ranks_without_report"] == list(range(8, 16))
    assert half["observed_numel_out"] == 2048 and half["group_membership"] is None
    nodes["n1"] = endpoint(range(8, 16))
    nodes["copy"] = nodes["n1"]
    full = summary()
    assert full["counted_world_ranks"] == list(range(16))
    assert full["observed_numel_in"] == full["observed_numel_out"] == 4096
    nodes["extra"] = endpoint([3, 18])
    nodes["extra"]["collective_timeouts"][0]["reports"][0]["numel_out"] = 257
    conflict = summary()
    assert conflict["outside_world"] == [18] and conflict["ambiguous_world_ranks"] == [3]
    assert conflict["observed_numel_out"] == 15 * 256


def test_failure_stack_distinguishes_nested_recomputation_from_forward_only():
    from io import BytesIO

    from flagscale_agent.react.training.diagnostics import failure

    raw = (
        b'[rank2]: File "a.py", line 22, in earlier_error\n'
        b"[rank2]: Traceback (most recent call last):\n"
        b'[rank2]: File "schedule.py", line 7, in backward_step\n'
        b'[rank1]: File "layer.py", line 20, in forward\n'
        b'[rank2]: File "checkpoint.py", line 32, in backward\n'
        b'[rank2]: File "layer.py", line 20, in forward\n'
        b'[rank1]: File "layout.py", line 10, in permute\n'
        b"[rank1]: torch.OutOfMemoryError: device\n"
        b'[rank2]: File "layout.py", line 10, in permute\n'
        b"[rank2]: torch.OutOfMemoryError: device\n"
    )
    result = failure.scan(BytesIO(raw))
    assert len(result["exception_sites"]) == 1
    first, second = result["exception_stacks"]
    assert first["calls"] == ["forward", "permute"]
    assert second["calls"] == ["backward_step", "backward", "forward", "permute"]
    stack = result["events"][1]["stack"]
    assert [f["log_line"] for f in stack] == [3, 5, 6, 9]
    assert stack[1]["file"] == "checkpoint.py"
    condensed = failure.scan(BytesIO(raw), details=False)["exception_stacks"][1]
    assert "frames" not in condensed and condensed["calls"] == second["calls"]
    assert condensed["reports"] == [{"rank": 2, "first_frame_line": 3, "error_line": 10}]


def test_failure_evidence_follows_rank_not_line_order():
    from io import BytesIO

    from flagscale_agent.react.training.diagnostics import failure

    raw = (
        b'[rank2]:   File "a.py", line 28, in forward\n'
        b'[rank10]:   File "b.py", line 4096, in backward\n'
        b"[rank2]: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 3.79 GiB. "
        b"GPU 2 has a total capacity of 79.18 GiB of which 3.72 GiB is free. "
        b"Including non-PyTorch memory, this process has 75.45 GiB memory in use. "
        b"Of the allocated memory 68.31 GiB is allocated by PyTorch, and 1.41 GiB "
        b"is reserved by PyTorch but unallocated.\r\n"
        b"[rank10]: torch.distributed.DistBackendError: \xff\n"
        b"[rank10]: Last error:\n"
        b"[rank10]: Cuda failure 2 'out of memory'\n"
        b"RuntimeError: don't echo arbitrary exception data\n"
    )
    result = failure.scan(BytesIO(raw))
    assert result["signal_lines"]["out of memory"] == 2
    a, b, c, d = result.pop("events")
    assert (a["line"], a["rank"], a["frame"]["file"]) == (3, 2, "a.py")
    assert a["memory"]["request"] == {"value": "3.79", "unit": "GiB"}
    assert a["memory"]["torch_allocated"]["value"] == "68.31"
    assert a["memory"]["free"]["value"] == "3.72"
    assert b["frame"]["file"] == "b.py" and b["rank"] == 10
    assert c == dict(rank=10, line=6, signals=["Cuda failure 2", "out of memory"])
    assert result["cuda_oom_status"] == [{"rank": 10, "first_line": 6}]
    assert d == dict(rank=None, line=7, signals=["RuntimeError"])
    assert failure.scan(BytesIO(raw), details=False) == result


def test_cuda_status_requires_exact_ranked_line_not_warnings_or_unrelated_codes():
    from flagscale_agent.react.training.diagnostics import failure

    lines = [
        b"Cuda failure 2 'out of memory'\n",
        b"[rank0]: Cuda failure 2\n",
        b"[rank0]: out of memory\n",
        b"[rank0]: Cuda failure 20 'out of memory'\n",
        b"[rank1]: Cuda failure 2 'out of memory' (example)\n",
    ]
    assert "cuda_oom_status" not in failure.scan(lines, details=False)
    status = b"[rank0]: Cuda failure 2 'out of memory'\r\n"
    scan = failure.scan([*lines, status, status], details=False)
    assert scan["cuda_oom_status"] == [{"rank": 0, "first_line": 6}]


def test_failed_run_inspection_does_not_publish_or_trust_replaced_output(call, rt):
    Path("patch").write_text("one")
    call("experiment", "acquire", **LEASE)
    for run, text in (("a", "first"), ("b", "second")):
        jobs = {
            "n": {"argv": [sys.executable, "-c", f"raise RuntimeError('{text}')"]},
            "m": {
                "argv": [
                    sys.executable,
                    "-c",
                    'print(\'TRAINING_RSI {"kind":"implementation","digest":"same"}\')',
                ]
            },
        }
        call("experiment", "submit", id=run, jobs=jobs, artifacts=["patch"], **LEASE)
        status = call("experiment", "wait", id=run, seconds=12)
        assert status["signal_lines"] == {"n": {"RuntimeError": 1}, "m": {}}
        assert status["diagnostic_query"] == {"action": "diagnose", "id": run}
        Path("patch").write_text("two")
    data = call("experiment", "diagnose", id="b", compare_id="a")
    assert data["verified"] == ["receipt_sha256", "argv_sha256", "output_sha256"]
    assert (
        data["endpoints"]["n"]["argv_sha256"] == status["settled"]["receipts"]["n"]["argv_sha256"]
    )
    assert (
        data["submitted_artifacts"]["patch"]
        == data["submission_delta"]["artifact_differences"]["patch"][1]
    )
    assert data["submission_delta"]["argv_changed"] == ["n"]
    assert set(data["submission_delta"]["artifact_differences"]) == {"patch"}
    delta = data["submission_delta"]
    assert delta["coverage_review"]["changed_files"] == ["patch"]
    assert delta["coverage_review"]["unchanged_digest_endpoints"] == ["m"]
    assert delta["implementation_comparison"]["n"]["same_digest"] is None
    assert data["endpoints"]["m"]["events"] == []
    assert data["endpoints"]["n"]["events"][0]["signals"] == ["RuntimeError"]
    assert not rt.store.history("measurement/b")
    Path(data["endpoints"]["n"]["path"]).write_text("changed\n")
    delta = call("experiment", "diagnose", id="a", compare_id="b")["submission_delta"]
    assert "log digest" in delta["implementation_comparison_error"]
    assert "coverage_review" not in delta
    history = []
    batch = rt.deliver(history)
    new = json.loads(history[-1]["content"].split("\n", 1)[1])["new"]
    arrivals = {row[0]: row[-1] for row in new}
    assert arrivals["settled/a@1"]["signal_lines"]["n"] == {"RuntimeError": 1}
    assert "log digest" in arrivals["settled/b@1"]["diagnostic_error"]
    assert arrivals["settled/b@1"]["endpoint_exit_codes"] == {"m": 0, "n": 1}
    rt.acknowledge(batch)
    assert not rt.deliver(history) and len(history) == 1
    call("experiment", "diagnose", id="b", error="log digest")
    status = call("experiment", "status", id="b")
    assert "diagnostic_error" in status and "signal_lines" not in status
    assert status["settled"]["receipts"]["n"]["exit_code"] == 1
    Path("search/runs/b/n/exit.json").write_text("{}")
    call("experiment", "diagnose", id="b", error="receipt identity")
    call("experiment", "release", **LEASE)


def test_conflicting_peak_unit_cannot_create_a_memory_residual(call):
    forecast = call(
        "research",
        "record",
        kind="prediction",
        id="mixed",
        data={
            "window": [2, 2],
            "metric": "peak_bytes",
            "unit": "ms",
            "metrics": {"peak_bytes": {"allocator": {"d": 64}}, "mean_step_ms": 9},
        },
    )["ref"]
    launch(call, "trial", log(), prediction=forecast)
    ref = call("measure", "training", experiment="trial", **SETTINGS)["ref"]
    result = call("measure", "residual", observed=ref, forecast=forecast)
    assert result["bound_before_intent"]
    assert "peak_bytes" in result["excluded_metrics"]
    assert [d["path"] for d in result["differences"]] == [["mean_step_ms"]]
    assert result["warnings"] and result["differences"][0]["residual"] == -1
    call("experiment", "release", **LEASE)


def test_progress_and_mixed_failure_frames_preserve_endpoint_records():
    from io import BytesIO

    from flagscale_agent.react.training.diagnostics import failure, with_progress

    lines = (
        b"iteration 1/ 10 | elapsed time per iteration (ms): 4.5 | "
        b"number of skipped iterations: 0 | number of nan iterations: 0\n"
        b'TRAINING_RSI {"kind":"update","iteration":1,"updated":true}\n'
        b'TRAINING_RSI {"kind":"update","iteration":2,"iteration":3,"updated":true}\n'
        b'[rank3]: File "loss.py", line 1, in forward\n'
        b'[rank4]: File "cast.py", line 2, in backward\n'
        b'[rank6]: File "loss.py", line 1, in forward\n'
        b'[rank7]: File "bucket.py", line 380, in start_param_sync\n'
        b"[rank7]:     assert self.param_gather_handle is None\n"
        b"[rank7]: AssertionError\n"
        b"[rank3]: torch.OutOfMemoryError: CUDA out of memory.\n"
        b"[rank4]: torch.OutOfMemoryError: CUDA out of memory.\n"
        b"[rank6]: torch.OutOfMemoryError: CUDA out of memory.\n"
    )
    markers = {}
    printed = []
    summary = failure.scan(with_progress(BytesIO(lines), markers, printed=printed), details=False)
    assert len(printed) == 1 and printed[0]["step_ms"] == 4.5 and printed[0]["line"] == 1
    assert markers == dict(
        last_iteration_header=dict(
            line=1, iteration=1, skipped=False, printed_interval=dict(step_ms=4.5, skips=0, nan=0)
        ),
        last_update_event=dict(line=2, iteration=1, updated=True),
        identity_records=dict(update=1),
        invalid_marker_lines=[3],
    )
    assert [(s["function"], s["ranks"]) for s in summary["exception_sites"]] == [
        ("start_param_sync", [7]),
        ("forward", [3, 6]),
        ("backward", [4]),
    ]
    assert summary["output_sha256"] == failure.scan(BytesIO(lines))["output_sha256"]


def test_failure_comparison_only_subtracts_unique_printed_losses(call):
    from flagscale_agent.react.training.diagnostics import failure

    def header(loss):
        return f"iteration 1/ 10 | elapsed time per iteration (ms): 45 | lm loss: {loss} |"

    launch(call, "base", header("1.246478e1"))
    launch(call, "trial", header("1.246354e1"))
    result = call("experiment", "diagnose", id="trial", compare_id="base")
    delta = result["submission_delta"]["printed_loss_comparison"]
    assert delta["diagnostic_only"] and delta["printed_only"]
    assert delta["iterations"][0]["observed_minus_reference"] == "-0.00124"
    assert delta["iterations"][0]["reference"][0]["line"] == 1
    node = result["endpoints"]["a"]
    for others in ({}, {"one": node, "two": node}):
        unmatched = failure.printed_losses({"a": node}, others)
        assert "observed_minus_reference" not in unmatched["iterations"][0]
    call("experiment", "release", **LEASE)


def test_megatron_timers_preserve_boundaries_and_partial_coverage(call):
    import hashlib

    header = "INFO:megatron.core.timers:max time across ranks (ms):\n"

    def row(i, ms):
        return (
            f" [2026-12-25 04:07:09.0] iteration {i}/ 6 | consumed samples: 128 | "
            f"elapsed time per iteration (ms): 5000.0 |\n{header}"
            f"    forward-backward ..................: {ms}\n"
        )

    log = Path("output.log")
    opts = dict(log=str(log), window=[4, 6])
    block = row(4, 5192.50) + "    optimizer ....: 151.01\n" + row(5, 4807.11) + row(6, 4336.30)
    log.write_text(header + "    setup .....: 500\n" + row(2, 246395.16) + block)
    data = call("measure", "timers", **opts)
    assert data["sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    assert data["diagnostic_only"] and data["reduction"] == "max_across_ranks"
    assert data["complete_iteration_headers"] and data["unbound_table_lines"] == [1]
    assert data["reported_counts"] == {"forward-backward": 3, "optimizer": 1}
    assert data["evidence_scope"]["shared_iteration_labels"] == [4]
    assert data["evidence_scope"]["exposed_ms"] is None
    assert data["evidence_scope"]["exclusive_ms"] is None
    assert not data["evidence_scope"]["additive_decomposition_verified"]
    assert data["evidence_scope"]["recoverable_upper_bound_ms"] is None
    assert data["evidence_scope"]["maximizing_rank_by_timer"] == {
        "forward-backward": None,
        "optimizer": None,
    }
    assert data["tables"][0]["timers"]["forward-backward"] == dict(line=8, ms=5192.50)
    assert data["mean_of_reported_max_ms"] == {"forward-backward": pytest.approx(4778.636667)}
    filtered = call("measure", "timers", symbols=["optimizer", "absent"], **opts)
    assert filtered["reported_counts"] == {"optimizer": 1, "absent": 0}
    assert filtered["evidence_scope"]["shared_iteration_labels"] == []
    assert filtered["mean_of_reported_max_ms"] == {}
    assert not call("measure", "timers", log=str(log))["mean_of_reported_max_ms"]
    for invalid in (
        row(4, 42) + block,
        block.replace("5/ 6", "5/ 8"),
        block.replace("5000.0 |\n", "5000.0 |\ninterleaved\n", 1),
        row(4, 42) + row(6, 42),
    ):
        log.write_text(invalid)
        result = call("measure", "timers", **opts)
        assert not result["complete_iteration_headers"] and not result["mean_of_reported_max_ms"]
    log.write_text(row(4, "nan"))
    call("measure", "timers", error="invalid timer duration", **opts)
    log.write_text(row(4, 42) + "    forward-backward ....: 100\n")
    call("measure", "timers", error="duplicate timer", **opts)

    def span(i, pair):
        return row(i, pair).replace("max time across ranks", "(min, max) time across ranks")

    log.write_text(span(4, "(1.0, 3.0)") + span(5, "(2,4)") + span(6, "(3, 5)"))
    ranges = call("measure", "timers", **opts)
    assert ranges["mean_of_reported_max_ms"] == {"forward-backward": 4}
    assert ranges["mean_of_reported_min_ms"] == {"forward-backward": 2}
    assert ranges["evidence_scope"]["peer_wait_ms"] is None
    assert "wait_for_peers" in ranges["evidence_scope"]["unknown"]
    assert ranges["tables"][0]["timers"]["forward-backward"] == dict(
        line=3, ms=3, min_ms=1, max_ms=3
    )
    assert ranges["evidence_scope"]["exposed_ms"] is None
    log.write_text(span(4, "(1,3)") + row(5, "4") + span(6, "(3,5)"))
    mixed = call("measure", "timers", **opts)
    assert not mixed["mean_of_reported_min_ms"]
    assert mixed["mean_of_reported_max_ms"] == {"forward-backward": 4}
    for value, error in [
        ("(4, 1)", "exceeds"),
        ("2", "expected (min, max)"),
        ("(1, NaN)", "invalid timer"),
        ("(2,)", "expected (min, max)"),
        ("(-1, 2)", "invalid timer"),
    ]:
        log.write_text(span(4, value))
        call("measure", "timers", error=error, **opts)


def test_rejected_markers_reveal_independent_loss_gap_in_one_pass(call, rt):
    extra = [
        {"kind": "implementation", "digest": "A"},
        {"kind": "log_span", "iteration": 1, "time_steps": 0, "loss_steps": 0},
        {"kind": "log_span", "iteration": 2, "time_steps": 2, "loss_steps": 2},
    ]
    text = log() + "".join("\nTRAINING_RSI " + json.dumps(e) for e in extra)
    launch(call, "badmarkers", text)
    args = dict(experiment="badmarkers", error="duplicate implementation", **SETTINGS)
    raw = call("measure", "training", **args)
    review = json.loads(raw.split("marker_review=")[1])
    assert review["diagnostic_only"] and "missing_update_loss" in review
    assert review["marker_counts"]["a"]["implementation"] == {"first_line": 1, "count": 2}
    assert review["marker_counts"]["b"]["implementation"]["count"] == 1
    assert review["invalid_span_lines"] == {"a": [8]}
    assert review["aggregate_loss_lines"] == {"a": [9]}
    assert not rt.store.history("measurement/badmarkers")
    path = Path("search/runs/badmarkers/a/output.log")
    path.write_text(text + " \n")
    assert "marker_review=" not in call("measure", "training", **args)


def test_megatron_log_span_keeps_raw_print_intervals_and_rejects_aggregate_loss(call):
    def row(i, t, ms):
        return (
            f"[2026-12-25 02:24:{t}] iteration {i}/2 | consumed samples: {i} | "
            f"elapsed time per iteration (ms): {ms} | global batch size: 1 | lm loss: 1.2 | "
            "number of skipped iterations: 0 | number of nan iterations: 0 |"
        )

    a, b = row(1, "04.355174", 247325.1), row(2, "12.662395", 127816.1)
    log = Path("stdout")
    log.write_text(f"{a}\nother line\n{b}\n")
    opts = dict(log=str(log), adapter="megatron", total=2, window=[2, 2])
    info = call("measure", "intervals", log=str(log))
    assert info["diagnostic_only"]
    assert info["adjacent_headers"] == [
        dict(
            first=1, last=2, log_gap_ms=8307.221, reported_step_ms=127816.1, line=3, previous_line=1
        )
    ]
    assert call("measure", "preview", **opts)["evidence"]["log_span_warning"]

    def marker(i, time_steps=1, loss_steps=1):
        return "TRAINING_RSI " + json.dumps(
            dict(kind="log_span", iteration=i, time_steps=time_steps, loss_steps=loss_steps)
        )

    for invalid, msg in [
        ("", "cover every"),
        (marker(1), "duplicate log_span"),
        (marker(2, 0, 0), "本步计入后"),
        ('TRAINING_RSI {"kind":"registered_coverage","matches":true}', "marker_counts"),
        (marker(2, 2), "time_steps"),
        (marker(2, 1, 2), "loss_steps"),
    ]:
        log.write_text(f"{a}\n{marker(1)}\n{b}\n{invalid}\n")
        call("measure", "preview", error=msg, **opts)
    log.write_text(f"{a}\n{marker(1)}\n{b}\n{marker(2)}\n")
    result = call("measure", "preview", **opts)
    assert result["evidence"]["log_span"] == "single_step"
    assert "log_span_warning" not in result["evidence"]
    assert call("measure", "intervals", log=str(log))["explicit_spans"][1]["line"] == 4


def test_missing_or_foreign_log_span_never_certifies_step_loss(call):
    call("experiment", "acquire", **LEASE)
    text = (
        "iteration 1/1 | consumed samples: 4 | elapsed time per iteration (ms): 4 | "
        "global batch size: 4 | lm loss: 1.2 | number of skipped iterations: 0 | "
        "number of nan iterations: 0 |"
    )
    settings = dict(adapter="megatron", total=1, window=[1, 1], endpoint="a")
    for name, extra in [
        ("plain", "---- arguments ----\n  recompute_num_layers ... 32\n---- end of arguments ----"),
        ("foreign", 'TRAINING_RSI {"kind":"log_span","iteration":1,"time_steps":1,"loss_steps":1}'),
    ]:
        jobs = {
            k: {"argv": [sys.executable, "-c", f"print({v!r})"]}
            for k, v in (("a", text), ("b", extra))
        }
        call("experiment", "submit", id=name, jobs=jobs, **LEASE)
        assert "settled" in call("experiment", "wait", id=name, seconds=12)
    call("measure", "training", experiment="foreign", error="logging endpoint", **settings)
    plain = call("measure", "training", experiment="plain", **settings)
    assert plain["scope"]["printed_only"] and not plain["scope"]["workload_complete"]
    assert plain["scope"]["log_span"] == "unobserved"
    observed = plain["printed_settings"]["endpoints"]
    assert observed["b"]["fields"]["recompute_num_layers"] == {"value": 32, "line": 2}
    assert observed["a"] == {"single_table": False, "fields": {}}
    assert (
        call("measure", "verify", observed=plain["ref"])["printed_settings"]
        == plain["printed_settings"]
    )
    assert call("experiment", "diagnose", id="plain")["printed_settings"]["endpoints"] == observed
    read = call("research", "get", ref="attempt/plain")
    assert read["run_facts"]["printed_settings"]["endpoints"] == observed
    output = call("report", "generate")["markdown"]
    assert "仅日志值" in output and "累计步数" in output
    call("experiment", "release", **LEASE)


def test_board_compares_submitted_manifests_only_within_exact_versions(call, rt):
    version = call("research", "candidate", id="A", data={"title": "A", "changes": "initial"})[
        "ref"
    ]
    for name, files in (
        ("one", {"params": "x", "patch": "a", "shared": "s"}),
        ("two", {"params": "y", "extra": "b", "shared": "s"}),
    ):
        rt.store.record(
            "main", "attempt", name, dict(candidate=version, artifacts=files), sources=[version]
        )
    board = call("research", "board")
    item = board["candidate"][0]
    assert item["artifact_variants"]["patch"] == {"attempt/one@1": "a", "attempt/two@1": None}
    assert item["artifact_variants"]["params"] == {"attempt/one@1": "x", "attempt/two@1": "y"}
    assert board["attempt"][0]["variant_paths"] == ["extra", "params", "patch"]
    assert "needs_recompute" not in item
    new = call(
        "research", "candidate", id="A", expected=1, data={"title": "A", "changes": "replacement"}
    )["ref"]
    rt.store.record("main", "attempt", "three", dict(candidate=new, artifacts={}), sources=[new])
    board = call("research", "board")
    assert "artifact_variants" not in board["candidate"][0]
    assert "variant_paths" not in board["attempt"][2]
    assert board["attempt"][1]["variant_paths"] == ["extra", "params", "patch"]


def test_failed_run_routed_to_investigation_only_by_explicit_handoff(call, rt, monkeypatch):
    from types import SimpleNamespace

    from flagscale_agent.react.training.runtime import TrainingRuntime

    contract = SimpleNamespace(
        id="first",
        goal="model memory",
        constraints={"role": "researcher", "investigation": "capacity"},
    )
    rt.child_env(contract)
    rt.store.record(
        "runtime", "worker", "first", {"status": "DONE"}, sources=["delegation/first@1"]
    )
    call("experiment", "acquire", **LEASE)
    candidate = call(
        "research", "candidate", id="C", data=dict(title="layout", changes="custom kernel")
    )["ref"]
    forecast = call("research", "record", kind="prediction", id="F", data=dict(candidate=candidate))
    text = (
        "[rank9]:[W1225 02:33:44 CUDACachingAllocator.cpp:3934] memory allocation "
        "failed with OOM on device 1 while trying to allocate 417333248 bytes "
        "(free: 29229056, total: 85017493504).\n"
        '[rank9]: File "bucket.py", line 380, in start_param_sync\n[rank9]: AssertionError'
    )
    jobs = {"n": {"argv": [sys.executable, "-c", f"print({text!r});raise SystemExit(1)"]}}
    call(
        "experiment",
        "submit",
        id="A",
        jobs=jobs,
        investigation="screen",
        **LEASE,
        **forecast["submit_fields"],
    )
    status = call("experiment", "wait", id="A", seconds=12)
    assert status["signal_lines"]["n"] == {"allocator_oom": 1, "AssertionError": 1}
    result = call("experiment", "diagnose", id="A")
    assert result["investigation"] == "screen"
    assert result["bound_predictions"] == ["prediction/F@1"]
    expected = ["attempt/A@1", "settled/A@1", "candidate/C@1", "prediction/F@1"]
    assert result["handoff_sources"] == expected
    info = result["endpoints"]["n"]
    assert info["allocator_oom"] == [{"rank": 9, "first_line": 1, "last_line": 1, "count": 1}]
    warning, assertion = info["events"]
    assert warning["device_index"] == 1 and warning["rank"] == 9
    assert warning["warning_local_stamp"] == "1225 02:33:44"
    assert warning["memory"]["free"] == dict(value="29229056", unit="bytes")
    assert assertion["frame"]["function"] == "start_param_sync"
    history = []
    rt.acknowledge(rt.deliver(history))
    body = json.loads(history[-1]["content"].split("\n", 1)[1])
    route = body["snapshot"]["investigations"]["capacity"]
    assert route["delegations"]["first"]["role"] == "researcher"
    assert route["delegations"]["first"]["sources"] == []
    assert route["linked_sources"] == []
    assert "settled/A@1" not in {r["ref"] for r in rt.store.heads("capacity")}
    call("experiment", "release", **LEASE)
    contract.id = "second"
    contract.constraints["sources"] = result["handoff_sources"]
    for key, val in rt.child_env(contract).items():
        monkeypatch.setenv(key, val)
    monkeypatch.setenv("FLAGSCALE_TASK_ID", "second")
    worker = TrainingRuntime(rt.store.root / "second")
    assert worker.grant is None
    history = []
    batch = worker.deliver(history)
    assert call("research", "related", ref="settled/A@1")["delivery"]["capacity"] == []
    worker.acknowledge(batch)
    delivery = call("research", "related", ref="settled/A@1")["delivery"]
    assert delivery["capacity"] == ["second"]
    assert delivery["main"] == ["main"]
    assert worker.store.delivery("settled/A@1", worker.issue) == {"capacity": ["second"]}
    packet = json.loads(history[-1]["content"].split("\n", 1)[1])
    assert "investigations" not in packet["snapshot"]
    incoming = {row[0]: row[-1] for row in packet["new"]}
    assert set(expected) <= incoming.keys()
    assert incoming["settled/A@1"]["exception_sites"]["n"][0]["ranks"] == [9]
    routes = rt.store.investigations(sources=expected)
    assert set(routes["capacity"]["linked_sources"]) == set(expected)


def test_allocator_probe_preserves_bytes_units_and_partial_coverage(call):
    event = dict(
        tag="fwd_entry",
        rank=8,
        local_rank=0,
        call=0,
        step=0,
        allocated=35436360704,
        reserved=35750150144,
        max_allocated=35439702528,
    )
    path = Path("mem.log")
    path.write_text(
        "unrelated\n"
        + "".join(
            "TRAINING_RSI_MEM " + json.dumps(v) + "\n"
            for v in [
                event,
                dict(event, unit="GiB"),
                dict(event, rank=True),
                dict(event, tag="after", call=1, device_free=0, device_total=85017493504),
            ]
        )
        + 'TRAINING_RSI_MEM {"rank":0,"rank":1,"tag":"a","allocated":1}\n'
    )
    result = call("measure", "memory_samples", log=str(path))
    assert result["diagnostic_only"] and result["observed_ranks"] == [8]
    assert result["invalid_marker_lines"] == [3, 4, 6]
    a, b = result["samples"]
    assert a["bytes"]["allocated"] == 35436360704 and a["GiB"]["allocated"] == 35436360704 / (
        1024**3
    )
    assert a["bytes"]["max_allocated"] != a["bytes"]["allocated"]
    assert b["call"] == 1 and b["line"] == 5
    assert "device_free" not in a["bytes"] and b["bytes"]["device_free"] == 0
    assert b["bytes"]["device_total"] == 85017493504


def test_scoped_free_memory_samples_never_mix_peak_and_current_counters():
    from flagscale_agent.react.training.diagnostics import memory

    item = dict(tag="before", rank=0, allocated=2, device_total=10, device_free=1)
    member = dict(rank=0, local_rank=0, hostname="host", device="d")
    check = dict(world=1, ok=True, participants=[member])
    a = memory.sample(item, 5)
    b = memory.sample(dict(item, allocated=5, device_free=3), 8)
    report = memory.correlate(["d"], {"n": "host"}, [("n", 1, check)], [("n", a), ("n", b)], [])
    assert report["device_free_scope"]["sampled_devices"] == 1
    assert report["device_free_scope"]["minimum_sample"]["line"] == 5
    row = report["by_device"]["d"]
    assert row["largest_sampled_allocation"]["line"] == 8
    assert row["least_sampled_device_free"]["bytes"]["allocated"] == 2
    for free in [11, -1, True]:
        with pytest.raises(ValueError):
            memory.sample(dict(item, device_free=free), 9)


def test_diagnose_matches_devices_from_all_receipts_without_guessing_order(call):
    import socket

    host = socket.gethostname()
    check = dict(
        ok=True,
        world=2,
        participants=[
            dict(rank=1, local_rank=0, hostname=host, device="d1"),
            dict(rank=0, local_rank=1, hostname=host, device="d2"),
        ],
    )
    sample = dict(tag="before", rank=1, local_rank=0, allocated=1 << 30, max_allocated=2 << 30)
    lines = {
        "a": [
            "TRAINING_RSI_CHECK " + json.dumps(check),
            'TRAINING_RSI {"kind":"peak","source":"allocator","device":"d2","bytes":42}',
        ],
        "b": [
            "TRAINING_RSI_MEM " + json.dumps(sample),
            "TRAINING_RSI_MEM " + json.dumps(dict(sample, local_rank=1, allocated=3 << 30)),
            'TRAINING_RSI {"kind":"peak","source":"allocator","device":"outside","bytes":8}',
            "[rank1]: torch.OutOfMemoryError: out of memory",
            "[rank1]: torch.OutOfMemoryError: repeated",
            "[rank9]: torch.OutOfMemoryError: outside process mapping",
            "[rank0]: memory allocation failed with OOM on device 0",
        ],
    }
    jobs = {}
    for node, rows in lines.items():
        text = "\n".join(rows)
        jobs[node] = {"argv": [sys.executable, "-c", f"print({text!r});raise SystemExit(1)"]}
    lease = dict(owner="o", devices=["d2", "d1"])
    call("experiment", "acquire", **lease)
    call("experiment", "submit", id="failed", jobs=jobs, **lease)
    compact = call("experiment", "wait", id="failed", until_settled=True, seconds=12)[
        "device_observations"
    ]
    data = call("experiment", "diagnose", id="failed")["device_observations"]
    rows = data.pop("by_device")
    assert compact == data and data["sampled_devices"] == data["devices_reporting_peak"] == 1
    assert data["exception_coverage"]["torch.OutOfMemoryError"] == {
        "reported": [1],
        "not_reported": [0],
        "outside_mapping": [9],
    }
    assert rows["d1"]["rank"] == 1 and rows["d1"]["sample_count"] == 1
    assert rows["d1"]["largest_sampled_allocation"]["GiB"]["allocated"] == 1
    assert rows["d1"]["largest_sampled_allocation"]["endpoint"] == "b"
    assert rows["d2"]["reported_peaks"][0]["bytes"] == 42
    assert "reported_peaks" not in rows["d1"] and "sample_count" not in rows["d2"]
    assert [r["line"] for r in data["rejected"]] == [2, 3]
    call("experiment", "release", **lease)


def test_printed_arguments_do_not_echo_values_or_infer_missing_entries():
    from flagscale_agent.react.training.diagnostics import arguments

    def table(*rows):
        data = [row.encode() + b"\n" for row in rows]
        t = arguments.ArgumentTable()
        assert list(t.index(data)) == data
        return t

    start, end = "----- arguments -----", "----- end of arguments -----"
    a = table(start, "  mode ..... private_A", "  long_field  2", "  x ... 1", end)
    b = table(
        start,
        "  long_field  2",
        "  mode ... private_B",
        "  x ... 1",
        "  x ... 2",
        "invalid",
        "  extra ... yes",
        end,
    )
    result = arguments.compare(a, b)
    assert "private" not in json.dumps(result)
    assert result["changed_lines"] == {"mode": {"reference": 2, "observed": 3}}
    assert result["unpaired_lines"]["x"] == {"reference": [4], "observed": [4, 5]}
    assert result["unpaired_lines"]["extra"] == {"reference": [], "observed": [7]}
    assert result["observed"]["unparsed_lines"] == [6]
    for other in [table(), table(start), table(end, start), table(start, end, start, end)]:
        assert "changed_lines" not in arguments.compare(a, other)
        assert not other.training_settings()

    settings = table(
        start,
        "  train_iters ... 10",
        "  recompute_method ... block",
        "  secret ... 123",
        "  recompute_num_layers ... private_value",
        "  num_layers ... 32",
        "  num_layers ... 30",
        "  seq_length ... 1e3",
        "  use_precision_aware_optimizer ... private_value",
        end,
    )
    assert settings.training_settings() == {
        "train_iters": {"line": 2, "value": 10},
        "recompute_method": {"line": 3, "value": "block"},
    }


def test_diagnose_pairs_by_device_not_rank_and_preserves_failed_prefix(call):
    import socket

    lease = dict(owner="o", devices=["d1", "d2"])
    call("experiment", "acquire", **lease)
    for name, rc, count in [("full", 0, 6), ("cut", 1, 1)]:
        participants = [
            dict(rank=i ^ rc, local_rank=i, hostname=socket.gethostname(), device=device)
            for i, device in enumerate(lease["devices"])
        ]
        events = [
            dict(kind="update", iteration=count, updated=True),
            dict(kind="peak", source="allocator", device="d2", bytes=100 + rc),
            dict(kind="peak", source="allocator", device="d1", bytes=1),
        ]
        if rc:
            events.append(events[-1])
        else:
            events.append(dict(events[-1], source="driver"))
        check = dict(ok=True, world=2, participants=participants)
        rows = ["TRAINING_RSI_CHECK " + json.dumps(check)]
        rows += ["TRAINING_RSI " + json.dumps(event) for event in events]
        rows += ["--- arguments ---", f"  mode .... {name}", "--- end of arguments ---"]
        code = f"print({chr(10).join(rows)!r});raise SystemExit({rc})"
        jobs = {"n": {"argv": [sys.executable, "-c", code]}}
        call("experiment", "submit", id=name, jobs=jobs, **lease)
        call("experiment", "wait", id=name, until_settled=True, seconds=12)
    call("experiment", "release", **lease)
    args = dict(id="cut", compare_id="full")
    summary = call("experiment", "diagnose", view="summary", **args)
    printed = summary["submission_delta"]["printed_arguments"]["endpoints"]["n"]
    assert printed["changed_lines"] == {"mode": {"reference": 7, "observed": 7}}
    assert "by_device" not in summary["device_observations"]
    compact = summary["submission_delta"]["reported_peak_comparison"]
    assert compact["diagnostic_only"] and compact["matched_pairs"] == 1
    assert "pairs" not in compact and compact["unpaired_count"] == 2
    assert compact["reference_progress"]["n"]["last_update_event"]["iteration"] == 6
    assert compact["observed_progress"]["n"]["last_update_event"]["iteration"] == 1
    assert compact["observed_progress"]["n"]["exit_code"] == 1
    delta = call("experiment", "diagnose", **args)["submission_delta"]
    report = delta["reported_peak_comparison"]
    assert [(p["source"], p["observed_count"]) for p in report["unpaired"]] == [
        ("allocator", 2),
        ("driver", 0),
    ]
    (pair,) = report["pairs"]
    assert set(pair) == {"device", "reference", "observed"}
    assert pair["device"] == "d2" and pair["reference"]["rank"] == 1
    assert pair["observed"]["rank"] == 0 and pair["observed"]["bytes"] == 101
    assert pair["observed"]["line"] == 3
    Path("search/runs/full/n/output.log").write_text("altered")
    broken = call("experiment", "diagnose", **args)["submission_delta"]
    assert "log digest" in broken["reported_peak_comparison_error"]
    assert "reported_peak_comparison" not in broken
    assert "log digest" in broken["printed_arguments_error"]
    assert "printed_arguments" not in broken


def test_ambiguous_device_mappings_do_not_produce_per_device_claims():
    from flagscale_agent.react.training.diagnostics import memory

    a = dict(rank=0, local_rank=0, device="x", hostname="left")
    b = dict(rank=1, local_rank=0, device="y", hostname="right")
    valid = dict(world=2, participants=[a, b], ok=True)
    swapped = dict(valid, participants=[dict(a, device="y"), dict(b, device="x")])
    for records in [
        [],
        [None],
        [dict(valid, ok=False)],
        [valid, swapped],
        [dict(valid, participants=[a])],
        [dict(valid, participants=[a, dict(b, rank=False)])],
        [dict(valid, participants=[a, dict(b, hostname="other")])],
        [dict(valid, participants=[a, dict(b, device="x")])],
    ]:
        result = memory.correlate(
            ["y", "x"],
            {"a": "left", "b": "right"},
            [("a", 1, row) for row in records],
            [],
            [],
        )
        assert "by_device" not in result and result["mapping_error"]


def test_diagnose_opt_in_marker_events_bound_to_verified_output(call):
    marker = 'PATH_TAKEN {"branch":"direct","count":2}'
    content = "\n".join(
        [
            "command echo " + marker,
            "[node0] " + marker,
            "[rank3]: PATH_TAKEN {",
            'PATH_TAKEN {"a":1,"a":2}',
            'PATH_TAKEN {"bytes":NaN}',
            'PATH_TAKEN_MORE {"seen":true}',
        ]
    )
    launch(call, "path", content)
    result = call("experiment", "diagnose", id="path", markers=["PATH_TAKEN", "OTHER"])
    assert "output_sha256" in result["verified"]
    events = result["endpoints"]["a"]["marker_events"]
    assert not events["OTHER"] and not result["endpoints"]["b"]["marker_events"]["PATH_TAKEN"]
    ok, *bad = events["PATH_TAKEN"]
    assert ok == dict(line=2, prefix="[node0] ", data=dict(branch="direct", count=2))
    assert [e["line"] for e in bad if e["invalid"]] == [3, 4, 5]
    call("experiment", "diagnose", id="path", markers=[".*"], error="literal event names")
    path = Path(result["endpoints"]["a"]["path"])
    path.write_text(marker)
    call("experiment", "diagnose", id="path", markers=["PATH_TAKEN"], error="digest")
    call("experiment", "release", **LEASE)


def test_concatenated_peaks_are_read_from_original_receipt_log(call, rt):
    import hashlib
    import socket

    devices = ["d", "extra"]
    group = dict(
        ok=True,
        world=2,
        participants=[
            dict(rank=i, local_rank=i, device=key, hostname=socket.gethostname())
            for i, key in enumerate(devices)
        ],
    )
    lines = log().splitlines()
    lines[1] += 'TRAINING_RSI {"kind":"peak","source":"allocator","device":"extra","bytes":1234}'
    text = "\n".join(lines)
    # The JSONL adapter requires plain records apart from training observations.
    # Put the participant check on the other endpoint.
    check = "TRAINING_RSI_CHECK " + json.dumps(group)
    jobs = {
        "a": {"argv": [sys.executable, "-c", f"print({text!r})"]},
        "b": {"argv": [sys.executable, "-c", f"print({check!r})"]},
    }
    lease = dict(owner="o", devices=devices)
    call("experiment", "acquire", **lease)
    call("experiment", "submit", id="joined", jobs=jobs, **lease)
    status = call("experiment", "wait", id="joined", seconds=12)
    sha = hashlib.sha256((text + "\n").encode()).hexdigest()
    assert status["settled"]["receipts"]["a"]["output_sha256"] == sha
    call("measure", "training", experiment="joined", **SETTINGS)
    result = rt.store.lookup("measurement/joined@1")["data"]
    assert result["logs"]["a"] == sha
    assert result["evidence"]["multi_event_lines"] == [dict(endpoint="a", line=2, count=2)]
    assert result["evidence"]["peak_bytes"] == {"allocator": {"d": 220, "extra": 1234}}
    diag = call("experiment", "diagnose", id="joined", markers=["TRAINING_RSI"])
    assert diag["device_observations"]["devices_reporting_peak"] == 2
    rows = diag["endpoints"]["a"]["marker_events"]["TRAINING_RSI"]
    assert [r["ordinal"] for r in rows if r["line"] == 2] == [1, 2]
    call("experiment", "release", **lease)


def test_adjacent_events_require_whole_markers_and_do_not_split_strings():
    from flagscale_agent.react.training.measurements import markers

    first = 'TRAINING_RSI {"text":"}TRAINING_RSI {"}'
    assert markers.decode_line(first + first) == [{"text": "}TRAINING_RSI {"}] * 2
    for tail in ("{}", "suffix", "TRAINING_RSI {", 'TRAINING_RSI {"a":1,"a":2}', "TRAINING_RSI []"):
        with pytest.raises(ValueError):
            markers.decode_line(first + tail)


def test_memory_distinguishes_local_storage_from_views_and_padding(call):
    weight = dict(rank=0, storage_id="weight", start=0, end=3, shape=[1024, 2048], itemsize=2)
    view = dict(weight, start=1, end=2, bytes=4 << 20, shape=[1024, 128])
    grad = dict(weight, start=1, storage_id="grad")
    path = Path("lifetimes.json")
    path.write_text(json.dumps([weight, view, grad]))
    result = call("measure", "memory", input=str(path))
    assert result["peak_bytes"] == {"0": 8 << 20}
    assert result["breakdown"]["0"] == {
        "at": 1,
        "bytes_by_storage": {"weight": 4 << 20, "grad": 4 << 20},
    }


def test_memory_comparison_keeps_unrelated_peak_and_reports_migration(call):
    def storage(name, start, end, size):
        return dict(storage_id=name, start=start, end=end, bytes=size, rank=0)

    fixed = [storage("base", 0, 8, 10), storage("early", 1, 3, 20)]
    path = Path("lifetimes.json")
    path.write_text(json.dumps(fixed))
    before = call("measure", "memory", input=str(path))
    assert before["peak_bytes"] == {"0": 30}
    for original, delta in [(15, 0), (25, -5)]:
        pair = dict(
            allocations=[*fixed, storage("late", 3, 7, original)],
            candidate=[*fixed, storage("late", 3, 7, 5)],
            capacity={"0": 40},
        )
        path.write_text(json.dumps(pair))
        result = call("measure", "memory", input=str(path))
        assert result["delta_bytes"] == {"0": delta}
        assert result["headroom_bytes"] == {"0": 10}
        assert result["parent_breakdown"]["0"]["at"] == (3 if delta else 1)
        assert result["breakdown"]["0"] == before["breakdown"]["0"]
    path.write_text(json.dumps({"allocations": fixed}))
    call("measure", "memory", input=str(path), error="both allocations and candidate")


def test_terminal_failure_contains_sampled_memory_and_print_intervals(call):
    call("experiment", "acquire", **LEASE)

    def event(tag, n, rank):
        return "TRAINING_RSI_MEM " + json.dumps(
            dict(tag=tag, allocated=n, rank=rank, max_allocated=8 << 30)
        )

    text = "\n".join(
        [
            event("enter", 2 << 30, 0),
            event("enter", 4 << 30, 7),
            "[2026-12-25 02:24:04.000] iteration 1/6 | elapsed time per iteration (ms): 240000",
            event("exit", 3 << 30, 7),
            'TRAINING_RSI_MEM {"rank": 1}',
            "[2026-12-25 02:24:12.000] iteration 2/6 | elapsed time per iteration (ms): 124000",
            "max time across ranks (ms):",
            "    optimizer .....: 15.2",
            "[rank0]: AssertionError",
        ]
    )
    jobs = {"a": {"argv": [sys.executable, "-c", f"print({text!r});raise SystemExit(1)"]}}
    call("experiment", "submit", id="alarm", jobs=jobs, **LEASE)
    state = call("experiment", "wait", id="alarm", seconds=12)
    progress = state["reported_progress"]["a"]
    assert progress["allocator_sample_ranks"] == [0, 7]
    assert progress["allocator_samples"]["enter"]["count"] == 2
    observed = progress["allocator_samples"]["enter"]["largest_observed_allocation"]
    assert observed["GiB"]["allocated"] == 4 and observed["GiB"]["max_allocated"] == 8
    assert progress["invalid_marker_lines"] == [5]
    queries = progress["read_only_queries"]
    assert call(**queries["intervals"])["adjacent_headers"] == [progress["first_adjacent_headers"]]
    assert call(**queries["memory_samples"])["samples"][1] == observed
    assert progress["max_timer_header_lines"] == [7]
    assert call(**queries["timers"])["tables"][0]["timers"]["optimizer"]["ms"] == 15.2
    call("experiment", "release", **LEASE)


def test_investigation_keeps_failed_run_separate_from_measurement(call, rt):
    store = rt.store
    a = store.record("main", "attempt", "A", {"purpose": "training", "candidate": "a"})
    end = store.record(
        "observer", "settled", "A", {"receipts": {"n": {"exit_code": 1}}}, sources=[a]
    )
    b = store.record("main", "attempt", "B", {"purpose": "training", "candidate": "b"})
    measured = store.record(
        "main",
        "measurement",
        "trial",
        {
            "attempt": "B",
            "window": [3, 5],
            "settings": {"total": 5},
            "evidence": {"log_span": "single_step"},
        },
        sources=[b],
    )
    bounds = dict(rank=[0, 3], step=3, stage="forward")
    issue = call(
        "research",
        "record",
        kind="issue",
        id="exposed",
        sources=[end, measured],
        data=dict(question="What delayed this consumer?", scope=bounds),
    )["ref"]
    scoped = call(
        "research",
        "record",
        kind="evidence",
        id="sample",
        investigation="exposed",
        sources=[issue],
        data=dict(summary="one observation", scope={"step": 3, "rank": 0}),
    )["ref"]
    board = call("research", "board")
    assert board["issue"][0]["declared_scope"] == bounds
    assert board["issue"][0]["used_by"] == [scoped]
    assert issue in str(rt.summary(compact=True)["latest"])
    result = call("research", "related", ref=scoped, upstream=True)
    scopes = result["evidence_scopes"]
    assert scopes[end] == {"attempt": "A", "exit_codes": {"n": 1}}
    assert scopes[measured]["attempt"] == "B" and scopes[measured]["window"] == [3, 5]
    assert scopes[measured]["log_span"] == "single_step"
    assert scopes[issue] == {"declared_scope": bounds}
    assert scopes[scoped]["declared_scope"] == {"step": 3, "rank": 0}
    assert "evidence_scopes" not in call("research", "related", ref=issue)


def test_related_upstream_preserves_versions_and_handles_cycles(call, rt):
    from flagscale_agent.react.training.store import records

    store = rt.store
    forecast = store.record("main", "prediction", "f", dict(value=50))
    a = store.record("main", "attempt", "A", {}, sources=[forecast])
    b = store.record("observer", "settled", "A", {}, sources=[a])
    first = store.record("main", "evidence", "test", {}, sources=[b, a])
    current = store.record("main", "prediction", "f", dict(value=60), expected=1)
    store.record("main", "evidence", "unrelated", {})
    records.append(
        store.path,
        store.task,
        [
            dict(kind="evidence", id="one", data={}, links={"a": [first, "evidence/two@1"]}),
            dict(kind="evidence", id="two", data={}, links={"b": ["evidence/one@1", a]}),
        ],
        write_id="cyclic",
        author="review",
    )
    assert "upstream" not in call("research", "related", ref="evidence/one")
    review = call("research", "related", ref="evidence/one", upstream=True)
    by_ref = {item["ref"]: item for item in review["upstream"]}
    assert set(by_ref) == {forecast, a, b, first, "evidence/two@1"}
    assert len(review["upstream"]) == len(by_ref)
    assert by_ref[forecast]["current"] == current
    assert by_ref[b]["author"] == "observer"
    assert by_ref[a]["inputs"] == {"input": [forecast]}
    assert "data" not in by_ref[forecast]


def test_forecast_feedback_exposes_only_cited_peaks_without_inventing_forecasts(call, rt):
    launch(call, "origin", log())
    ref = call("measure", "training", experiment="origin", **SETTINGS)["ref"]
    data = dict(
        window=[2, 2], metrics={"mean_step_ms": {"lower": 8, "upper": 10}}, note="maybe less memory"
    )
    saved = call("research", "record", kind="prediction", id="time", data=data, sources=[ref])
    links = saved["measurement_links"]
    assert links["peak_inputs"] == {
        ref: dict(
            window=[2, 2],
            observed_envelope_bytes={"allocator": dict(devices=1, min_lower=220, max_upper=220)},
        )
    }
    assert "peak_projection" in links["peak_hint"]
    assert rt.store.lookup(saved["ref"])["data"] == data
    unrelated = call("research", "record", kind="prediction", id="other", data=data)
    assert "peak_inputs" not in unrelated.get("measurement_links", {})
    projected = call(
        "research",
        "record",
        kind="prediction",
        id="peaks",
        data=data,
        peak_projection=dict(reference=ref, source="allocator", all_observed_delta_bytes=-2),
    )
    assert "peak_inputs" not in projected["measurement_links"]


def test_partial_transport_signals_are_unverified_and_never_publish_log_text(rt):
    from flagscale_agent.react.training import diagnostics

    root = rt.store.root
    folder = root / "search/runs/pending/n"
    folder.mkdir(parents=True)
    log = folder / "partial-local.log"
    log.write_bytes(
        b"AssertionError: old\n"
        + b"x" * 70000
        + b"\nPrivateNameError: secret\nexample OSError: AF_UNIX path too long\n"
        + b"[rank2]: OSError: AF_UNIX path too long\nRuntimeError: incomplete"
    )
    attempt = {"jobs": {"n": {}}}
    status = diagnostics.endpoint_progress(rt.store, "pending", attempt)
    assert status["missing_receipts"] == ["n"]
    assert not status["verified_endpoints"] and not status["invalid_receipts"]
    preview = status["unverified_tail"]
    assert preview["signal_lines"] == {"n": {"unix_socket_path_too_long": 1}}
    assert "loader_ipc" in preview["socket_probe"]
    assert "PrivateName" not in str(status) and "secret" not in str(status)
    assert not rt.store.history("settled/pending")
    second = folder / "partial-second.log"
    second.touch()
    assert "unverified_tail" not in diagnostics.endpoint_progress(rt.store, "pending", attempt)
    second.unlink()
    log.rename(folder / "original.log")
    log.symlink_to(folder / "original.log")
    assert "unverified_tail" not in diagnostics.endpoint_progress(rt.store, "pending", attempt)


def test_socket_path_failure_points_to_loader_probe_after_receipt(call):
    call("experiment", "acquire", **LEASE)
    script = "print('OSError: AF_UNIX path too long'); raise SystemExit(1)"
    jobs = {"n": {"argv": [sys.executable, "-c", script]}}
    call("experiment", "submit", id="ipc", jobs=jobs, **LEASE)
    status = call("experiment", "wait", id="ipc", seconds=10)
    assert status["settled"]["receipts"]["n"]["exit_code"] == 1
    assert "endpoint_progress" not in status
    assert "loader_ipc" in status["socket_probe"]
    assert status["signal_lines"]["n"] == {"OSError": 1, "unix_socket_path_too_long": 1}
    assert call("experiment", "diagnose", id="ipc")["socket_probe"] == status["socket_probe"]


def test_dataset_cache_failure_is_specific_and_does_not_publish_paths(rt, call):
    from flagscale_agent.react.training import diagnostics

    line = "[rank0]: Exception: Failed to write dataset materials to the data cache directory."
    folder = rt.store.root / "search/runs/draft/n"
    folder.mkdir(parents=True)
    log = folder / "partial-test.log"
    errors = "OSError: [Errno 30] Read-only file system: '/private-input'\n"
    log.write_text(errors + "example " + line + "\n" + line)
    attempt = {"jobs": {"n": {}}}
    assert "unverified_tail" not in diagnostics.endpoint_progress(rt.store, "draft", attempt)
    text = errors + line + " Please supply a directory via path_to_cache.\n"
    log.write_text(text)
    tail = diagnostics.endpoint_progress(rt.store, "draft", attempt)["unverified_tail"]
    assert tail["signal_lines"] == {"n": {"dataset_cache_write_failed": 1}}
    assert "/private-input" not in str(tail)
    assert not rt.store.history("settled/draft")

    call("experiment", "acquire", **LEASE)
    jobs = {"n": {"argv": [sys.executable, "-c", f"print({text!r}); raise SystemExit(1)"]}}
    call("experiment", "submit", id="cache", jobs=jobs, **LEASE)
    status = call("experiment", "wait", id="cache", seconds=10)
    assert status["settled"]["receipts"]["n"]["exit_code"] == 1
    assert status["dataset_cache"] == tail["dataset_cache"]
    assert status["dataset_cache"]["endpoints"] == ["n"]
    assert "--data-cache-path" in status["dataset_cache"]["scope"]
    assert "shared_memory" not in status and "cuda_oom" not in status
    assert call("experiment", "diagnose", id="cache")["dataset_cache"] == status["dataset_cache"]


def test_shared_memory_enospc_scope_before_and_after_settlement(rt, call):
    from flagscale_agent.react.training import diagnostics

    line = (
        "[rank3]: Error while creating shared memory segment /dev/shm/nccl-private "
        "(size 34210176), error: No space left on device (28)"
    )
    text = "\n".join(
        [
            "OSError: [Errno 28] No space left on device",
            line.replace("/dev/shm/", "/tmp/"),
            line.replace("(28)", "(13)"),
            line,
            "",
        ]
    )
    folder = rt.store.root / "search/runs/draft/n"
    folder.mkdir(parents=True)
    (folder / "partial-test.log").write_text(text)
    preview = diagnostics.endpoint_progress(rt.store, "draft", {"jobs": {"n": {}}})
    tail = preview["unverified_tail"]
    assert tail["signal_lines"] == {"n": {"shm_enospc": 1}}
    assert "nccl-private" not in str(tail)
    assert not rt.store.history("settled/draft")

    call("experiment", "acquire", **LEASE)
    jobs = {"n": {"argv": [sys.executable, "-c", f"print({text!r}); raise SystemExit(1)"]}}
    call("experiment", "submit", id="shm", jobs=jobs, **LEASE)
    status = call("experiment", "wait", id="shm", seconds=10)
    assert status["signal_lines"]["n"]["shm_enospc"] == 1
    assert status["shared_memory"] == tail["shared_memory"]
    assert status["shared_memory"]["endpoints"] == ["n"]
    assert "cuda_oom" not in status and "allocation_scope" not in status
    partial = diagnostics.endpoint_progress(rt.store, "shm", {"jobs": {**jobs, "pending": {}}})
    assert partial["missing_receipts"] == ["pending"]
    assert partial["shared_memory"] == status["shared_memory"]
    assert call("experiment", "diagnose", id="shm")["shared_memory"] == status["shared_memory"]
