"""Self-contained traces for branch, time boundary and executor isolation checks."""

import json
import subprocess

import pytest

from .replay import UNKNOWN, replay, replay_turns
from .test_runtime import rt as rt
from flagscale_agent.react.training.research_guard import ResearchGuard


@pytest.fixture
def trace(rt):
    # Preserve exact program-generated delivery and acknowledgment metadata.
    root = rt.store.root
    directory = root / ".flagscale" / "sessions" / rt.session
    directory.mkdir(parents=True)
    trace_file = directory / "conversation_full.json"
    messages = [
        dict(role="user", content="Task at time zero"),
        dict(
            role="assistant",
            content=[
                dict(type="thinking", thinking="NOT FOR EXPORT"),
                dict(type="tool_use", id="t0", name="read_file", input=dict(path="old.log")),
            ],
        ),
        dict(
            role="user",
            content=[dict(type="tool_result", tool_use_id="t0", content="then")],
        ),
    ]
    first = rt.record(dict(kind="question", id="q", data={"question": "what is exposed?"}))
    rt.acknowledge(rt.deliver(messages))
    cut = len(messages)
    rt.record(dict(kind="question", id="q", expected=1, data={"judgment": "FUTURE"}))
    rt.store.delegate("FUTURE", {"role": "design", "sources": [first]}, "later investigation")
    rt.acknowledge(rt.deliver(messages))
    messages += [
        dict(
            role="assistant",
            content=[dict(type="tool_use", id="t1", name="read_file", input=dict(path="old.log"))],
        ),
        dict(
            role="user",
            content=[dict(type="tool_result", tool_use_id="t1", content="FUTURE")],
        ),
    ]
    trace_file.write_text(json.dumps(dict(session_id=rt.session, messages=messages)))
    return cut, trace_file


def test_branch_uses_only_observations_at_cut_and_is_disposable(rt, trace):
    stop, trace_file = trace
    before = rt.store.path.read_bytes(), trace_file.read_bytes()
    with replay(rt.store.root, rt.session, stop=stop, revision=1) as sim:
        branch = sim.rt.store.root
        assert branch != rt.store.root
        assert sim.task == "Task at time zero"
        assert "NOT FOR EXPORT" not in str(sim.messages)
        assert "FUTURE" not in str(sim.messages)
        assert "FUTURE" not in sim.call("plan_status", {})
        assert b"FUTURE" not in sim.rt.store.path.read_bytes()
        assert not sim.rt.pending()
        assert sim.rt.store.current("question/q") == "question/q@1"
        assert sim.rt.store.investigations() == {}
        saved = sim.call("read_file", dict(path="old.log"))
        assert json.loads(saved)["result"] == "then"
        assert sim.call("read_file", dict(path="new.log")) == UNKNOWN
        history = []
        sim.rt.acknowledge(sim.rt.deliver(history))
        assert "FUTURE" not in str(history)
        outcome = sim.respond(
            [
                dict(
                    id="call1",
                    name="research",
                    arguments=dict(
                        action="question",
                        id="q",
                        expected=1,
                        data={"judgment": "sandbox"},
                        sources=["question/q@1"],
                    ),
                )
            ]
        )
        result = outcome["content"][0]
        assert result["tool_use_id"] == "call1"
        assert json.loads(result["content"])["ref"] == "question/q@2"
        batch = sim.rt.deliver(history)
        assert [r["ref"] for r in batch] == ["question/q@2"]
        sim.rt.acknowledge(batch)
        result = sim.respond(
            [
                dict(id="call2", name="research", input=dict(action="get", ref="question/q@2")),
                dict(id="call3", name="research", input=dict(action="finish")),
            ],
            intercept=lambda name, a: "review" if a.get("action") == "finish" else None,
        )
        assert json.loads(result["content"][0]["content"])["data"]["judgment"] == "sandbox"
        assert result["content"][1]["content"] == "review"
        assert not sim.rt.pending()
    assert not branch.exists()
    assert (rt.store.path.read_bytes(), trace_file.read_bytes()) == before
    with replay(rt.store.root, rt.session, stop=stop, revision=1) as replica:
        assert replica.rt.store.current("question/q") == "question/q@1"


def test_restore_diagnostics_uses_only_exact_pre_cut_tool_results(rt, trace):
    from unittest.mock import Mock

    stop, file = trace
    doc = json.loads(file.read_bytes())
    args = dict(
        action="verify",
        observed="measurement/b@2",
        reference="measurement/a@1",
        window=[4, 6],
        atol=0.01,
        rtol=0.01,
    )
    valid = dict(
        diagnostic_only=True,
        observed=args["observed"],
        reference=args["reference"],
        scope=dict(window=[4, 6], total=6, compared_steps=dict(first=1, last=6)),
        numerical=dict(
            max_error=0,
            metric="loss",
            compared_fields=["samples"],
            updates=[dict(iteration=i, within_tolerance=True) for i in range(1, 7)],
        ),
    )
    turns = []
    cases = (
        (args, valid),
        (dict(args, window=[2, 4]), valid),
        (dict(args, reference="measurement/a@2"), valid),
        (dict(args, atol=1), dict(valid, diagnostic_only=False)),
        (dict(args, observed="measurement/b@3"), "missing"),
        (dict(args, observed="measurement/b@4"), dict(valid, observed="measurement/b@4")),
    )
    for i, (requested, returned) in enumerate(cases):
        use = dict(type="tool_use", name="measure", id=str(i), input=requested)
        result = dict(
            type="tool_result", tool_use_id=str(i), content=json.dumps({"common_window": returned})
        )
        turns.extend([dict(role="assistant", content=[use]), dict(role="user", content=[result])])
    doc["messages"][stop:stop] = turns
    file.write_text(json.dumps(doc))
    with replay(rt.store.root, rt.session, stop=stop + len(turns) - 2, revision=1) as sim:
        assert sim.restore_diagnostics() == []
        sim.rt.research_guard = Mock()
        assert sim.restore_diagnostics() == [stop + 1]
        sim.rt.research_guard.note_diagnostic.assert_called_once_with(valid, args)


def test_never_executes_proposed_effects(rt, trace, monkeypatch):
    def unexpected(*a, **kw):
        pytest.fail("external command")

    monkeypatch.setattr(subprocess, "Popen", unexpected)
    monkeypatch.setattr("flagscale_agent.react.training.tools.with_run_facts", unexpected)
    monkeypatch.setattr("flagscale_agent.react.training.tools.cited_timer_coverage", unexpected)
    monkeypatch.setattr("flagscale_agent.react.training.tools.expand_peak_projection", unexpected)
    stop, _ = trace
    with replay(rt.store.root, rt.session, stop=stop, revision=1) as sim:
        for name, args in (
            ("shell", {"command": "whoami"}),
            ("experiment", {"action": "submit"}),
            ("experiment", {"action": "release"}),
            ("dispatch_many", {"specs": []}),
            ("spawn_worker", {}),
            ("research", {"action": "finish", "outcome": "complete"}),
            ("research", {"action": "stage"}),
            ("research", {"action": "record", "kind": "settled"}),
            ("research", {"action": "record", "kind": "prediction", "peak_projection": {}}),
            (
                "research",
                dict(action="record", kind="prediction", id="nested", data={"peak_projection": {}}),
            ),
            ("research", {"action": "checkpoint", "artifacts": []}),
            ("measure", {"action": "training"}),
        ):
            assert sim.call(name, args) == UNKNOWN
        saved = sim.call("research", dict(action="record", kind="evidence", id="draft", data={}))
        ref = json.loads(saved)["ref"]
        row = sim.call("research", dict(action="read", ref=ref, ledger_only=False))
        assert json.loads(row)["ref"] == ref
        assert sim.rt.finish is None


def test_redeliver_can_reexamine_visible_result_once(rt, trace):
    stop, _ = trace
    with replay(
        rt.store.root, rt.session, stop=stop, revision=1, redeliver=["question/q@1"]
    ) as sim:
        assert sim.rt.store.heads("q")[0]["ref"] == "question/q@1"
        batch = sim.rt.deliver([])
        assert [r["ref"] for r in batch] == ["question/q@1"]
        sim.rt.acknowledge(batch)
        assert not sim.rt.pending()
    with pytest.raises(ValueError, match="redeliver"):
        with replay(rt.store.root, rt.session, stop=stop, revision=1, redeliver=["question/q@2"]):
            pytest.fail("future receipt")


def test_mismatched_time_or_session_and_secret_rejected(rt, trace):
    stop, trace_file = trace
    for i, revision, error in (
        (stop, 2, "after observation"),
        (stop, 0, "predates"),
        (2, 0, "observation"),
    ):
        with pytest.raises(ValueError, match=error):
            with replay(rt.store.root, rt.session, stop=i, revision=revision):
                pytest.fail("crossed replay boundary")
    data = json.loads(trace_file.read_bytes())
    data["session_id"] = "other"
    trace_file.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="session"):
        with replay(rt.store.root, rt.session, stop=stop, revision=1):
            pytest.fail("crossed session boundary")
    data["session_id"] = rt.session
    data["messages"][0]["content"] = "API_KEY=" + "x" * 32
    trace_file.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="credentials"):
        with replay(rt.store.root, rt.session, stop=stop, revision=1):
            pytest.fail("credential copied")


def test_simulated_delegation_subscribes_only_to_requested_versions(rt, trace, monkeypatch):
    def never(*args, **kwargs):
        pytest.fail("unexpected shell or worker process")

    monkeypatch.setattr(subprocess, "Popen", never)
    marker = rt.store.root / "do-not-create"
    stop, _ = trace
    with replay(rt.store.root, rt.session, stop=stop, revision=1) as sim:
        row = json.loads(
            sim.call(
                "research",
                {
                    "action": "record",
                    "kind": "evidence",
                    "id": "diag",
                    "data": {
                        "summary": "slow rank\nssh node command",
                        "logs": ["PRIVATE"],
                        "jobs": {"raw": "PRIVATE"},
                        "finding": "x" * 2000,
                        "question": {"raw": "PRIVATE"},
                    },
                },
            )
        )
        refs = ["question/q@1", row["ref"]]
        sim.call(
            "research", dict(action="question", id="q", expected=1, data={"question": "later"})
        )
        spec = dict(
            goal="What do these timers tell us?",
            output_ptr=str(marker),
            acceptance=[dict(kind="check_command", check=f"touch {marker}")],
            inputs=[dict(kind="path", value=str(marker))],
            constraints=dict(
                writable=[str(marker)],
                role="researcher",
                investigation="q",
                sources=refs,
                submit=dict(owner="unsafe"),
            ),
        )
        supplied = []

        def answer(role, goal, evidence):
            supplied.append((role, goal, evidence))
            return "Only rank zero observed."

        result = sim.delegate(spec, answer)
        assert result["simulated"] and not result["accepted"]
        assert result["status"] == "SIMULATED"
        assert sim.delegate(spec, answer) == result
        [(role, goal, evidence)] = supplied
        assert (role, goal) == ("researcher", spec["goal"])
        assert list(evidence) == refs
        assert evidence[refs[0]]["question"] == "what is exposed?"
        assert not any(word in str(evidence) for word in ("PRIVATE", "later", "FUTURE", "ssh"))
        assert len(evidence[refs[1]]["finding"]) < 2000
        delegation = sim.rt.store.lookup(result["delegation"])
        assert delegation["links"]["input"] == refs
        assert not marker.exists()
        assert "unsafe" not in str(delegation)
        assert result["worker"] in sim.call("research", dict(action="decisions"))
        assert result["worker"] in [r["ref"] for r in sim.rt.pending()]
        assert "Only rank zero observed" in str(sim.rt.handoff("q"))
        assert "No commands" in sim.rt.store.lookup(result["worker"])["data"]["self_report"]
        assert not rt.store.history(result["worker"])


def test_simulated_delegation_rejects_private_missing_sources_and_untrusted_failure(rt, trace):
    stop, _ = trace
    with replay(rt.store.root, rt.session, stop=stop, revision=1) as sim:
        note = sim.rt.checkpoint("PRIVATE")["ref"]
        for ref in (note, "question/q@2", "question/q"):
            with pytest.raises(ValueError):
                sim.delegate(
                    dict(goal="goal", constraints=dict(role="experiment", sources=[ref])),
                    lambda *_: pytest.fail("no callback on private/future data"),
                )
        assert not sim.rt.store.investigations()

        def fail(*args):
            raise RuntimeError("private model exception")

        with pytest.raises(ValueError, match="training role"):
            sim.delegate(dict(goal="goal", constraints=dict(role="design")), fail)
        result = sim.delegate(dict(goal="goal", constraints=dict(role="researcher")), fail)
        assert result["status"] == "SIMULATION_FAILED"
        assert "private model exception" not in str(sim.rt.store.lookup(result["worker"]))


def test_replay_turns_delivers_worker_feedback_before_review_and_never_publishes(rt, trace):
    stop, _ = trace
    with replay(rt.store.root, rt.session, stop=stop, revision=1) as sim:
        spec = dict(
            goal="Which rank is missing?",
            constraints={"role": "researcher", "sources": ["question/q@1"]},
        )
        responses = []

        def review(packet):
            responses.append(packet["event"])
            return {
                "question": "Any direct observations?",
                "concern": "limited coverage",
                "refs": ["question/q@2"],
            }

        sim.rt.research_guard = ResearchGuard(sim.rt, review, task=lambda: sim.task)

        def next_turn(events, previous):
            if previous is None:
                assert "question/q@1" in str(events)
                return [dict(id="d", name="dispatch_many", arguments={"specs": [spec]})]
            [reply] = previous["content"]
            result = json.loads(reply["content"])
            if reply["tool_use_id"] == "d":
                [worker] = result
                assert worker["worker"] in str(events)
                assert "worker_feedback" in str(events)
                assert "Missing row" in worker["self_report"]
                return [
                    dict(
                        id="q",
                        name="research",
                        arguments=dict(
                            action="question",
                            id="q",
                            expected=1,
                            sources=[worker["worker"]],
                            data={"judgment": "Needs a trace"},
                        ),
                    )
                ]
            if reply["tool_use_id"] == "q":
                assert result["ref"] == "question/q@2"
                assert "Needs a trace" in str(events)
            else:
                assert not result["committed"]
                review = sim.rt.store.lookup(result["review_ref"])
                assert review["data"]["challenge"] == result["challenge"]
            return [
                dict(
                    id="end",
                    name="research",
                    arguments=dict(action="finish", outcome="complete", summary="Unverified"),
                )
            ]

        log = replay_turns(sim, next_turn, rounds=6, worker_answer=lambda *_: "Missing row")
        assert [r["finish"] for r in log] == [False, False, False, True]
        assert responses == ["finish"]
        assert "Missing row" not in str(log)
        assert sim.rt.finish is None
        assert not (sim.rt.store.root / "delivery").exists()


def test_replay_turns_without_worker_answer_never_dispatches(rt, trace):
    stop, _ = trace
    with replay(rt.store.root, rt.session, stop=stop, revision=1) as sim:

        def next_turn(events, previous):
            if previous:
                assert previous["content"][0]["content"] == UNKNOWN
                return []
            return [
                dict(
                    id="d",
                    name="spawn_worker",
                    arguments=dict(goal="inspect", constraints={"role": "researcher"}),
                )
            ]

        [entry] = replay_turns(sim, next_turn, rounds=3)
        assert entry["unknown"] == 1
        assert not sim.rt.store.investigations()


@pytest.fixture
def alternate_trace(rt):
    from flagscale_agent.react.training.reporting import measurement_scope
    from flagscale_agent.react.training.store import device_group

    root = rt.store.root
    trace = root / ".flagscale" / "sessions" / rt.session / "conversation_full.json"
    trace.parent.mkdir(parents=True)
    doc = dict(session_id=rt.session, messages=[dict(role="user", content="Compare the run.")])
    attempt = rt.store.record("main", "attempt", "trial", dict(devices=["dev1"]))
    past = rt.store.record("main", "attempt", "base", dict(devices=["dev2"]))
    control = rt.store.record(
        "main",
        "measurement",
        "ctrl",
        dict(attempt="base", settings=dict(total=3), workload_complete=True),
        sources=[past],
    )
    data = dict(
        attempt="trial",
        window=[2, 2],
        settings=dict(total=2, reference=control),
        workload_complete=True,
        value=4,
    )
    observed = rt.store.record("main", "measurement", "trial", data, sources=[attempt, control])
    rt.acknowledge(rt.deliver(doc["messages"]))
    args = dict(action="verify", observed=observed, window=[1, 2])
    response = dict(
        ref=observed,
        device_group=device_group(["dev1"]),
        alternate_window=dict(
            diagnostic_only=True,
            observed=observed,
            scope=measurement_scope(dict(data, window=[1, 2])),
            timing=dict(observed=dict(mean_step_ms=7, steps_ms=[[1, 10], [2, 4]])),
            performance=dict(first=1, last=2, count=2, mean_step_ms=7),
        ),
    )

    def send(*, error=False, revised=False):
        turns = doc["messages"]
        key = str(len(turns))
        use = dict(type="tool_use", name="measure", id=key, input=args.copy())
        result = dict(
            type="tool_result", tool_use_id=key, content=json.dumps(response), is_error=error
        )
        turns.extend([dict(role="assistant", content=[use]), dict(role="user", content=[result])])
        if revised:
            rt.store.record(
                "main", "measurement", "trial", data, expected=1, sources=[attempt, control]
            )
            rt.acknowledge(rt.deliver(turns))
        trace.write_text(json.dumps(doc))
        return dict(stop=len(turns), revision=5 if revised else 4)

    return args, response, send


def test_restore_only_latest_complete_alternate_at_cut(rt, alternate_trace):
    args, response, send = alternate_trace
    alt = response["alternate_window"]
    send()
    alt["performance"]["mean_step_ms"] = 8
    alt["timing"]["observed"] = dict(mean_step_ms=8, steps_ms=[[1, 12], [2, 4]])
    cut = send()
    # Both a later call with the same arguments and a later ledger correction must stay invisible.
    alt["performance"]["mean_step_ms"] = 99
    alt["timing"]["observed"] = dict(mean_step_ms=99, steps_ms=[[1, 194], [2, 4]])
    later = send(revised=True)
    with replay(rt.store.root, rt.session, **cut) as sim:
        guard = sim.rt.research_guard = ResearchGuard(sim.rt, None, lambda: "")
        before = sim.rt.store.heads("main")
        assert sim.restore_diagnostics() == [cut["stop"] - 1]
        notes = guard.packet(before, "finish")["decisions"]["diagnostic_windows"]
        assert notes == [
            dict(
                observed=args["observed"],
                observed_device_group=response["device_group"],
                window=[1, 2],
                observed_mean_ms=8,
                diagnostic_only=True,
                workload_complete=True,
            )
        ]
        assert sim.rt.store.heads("main") == before
        assert "reference" not in notes[0] and "steps_ms" not in notes[0]
    with replay(rt.store.root, rt.session, **later) as sim:
        guard = sim.rt.research_guard = ResearchGuard(sim.rt, None, lambda: "")
        assert sim.restore_diagnostics() == []
        assert (
            "diagnostic_windows"
            not in guard.packet(sim.rt.store.heads("main"), "finish")["decisions"]
        )


@pytest.mark.parametrize(
    "case",
    [
        "is_error",
        "historical",
        "prefix_mismatch",
        "unversioned",
        "future",
        "window",
        "boolean",
        "reference",
        "partial_common",
        "mixed",
        "missing_group",
        "different_group",
        "missing_workload",
        "scope",
        "missing_timing",
        "no_series",
        "partial_series",
        "zero",
        "nonfinite",
        "mismatch",
        "mixed_timing",
    ],
)
def test_restore_skips_invalid_alternate_without_falling_back(rt, alternate_trace, case):
    from unittest.mock import Mock

    args, response, send = alternate_trace
    alt = response["alternate_window"]
    timing = alt["timing"]["observed"]
    if case == "is_error":
        send()  # An error for identical arguments supersedes the older archived reply.
    elif case == "historical":
        response["historical"] = True
    elif case == "prefix_mismatch":
        response["ref"] = "measurement/other@1"
    elif case in ("unversioned", "future"):
        ref = "measurement/trial" if case == "unversioned" else "measurement/trial@2"
        args["observed"] = response["ref"] = alt["observed"] = ref
    elif case == "window":
        args["window"] = [2, 2]
    elif case == "boolean":
        args["window"] = [True, 2]
    elif case == "reference":
        args["reference"] = None
    elif case == "partial_common":
        args["atol"] = 0.01
    elif case == "mixed":
        response["common_window"] = {}
    elif case == "missing_group":
        del response["device_group"]
    elif case == "different_group":
        response["device_group"] = "another"
    elif case == "missing_workload":
        del alt["scope"]["workload_complete"]
    elif case == "scope":
        alt["scope"]["window"] = [2, 2]
    elif case == "missing_timing":
        del alt["timing"]
    elif case == "no_series":
        del timing["steps_ms"]
    elif case == "partial_series":
        timing["steps_ms"].pop()
    elif case == "zero":
        timing["steps_ms"][0][1] = 0
    elif case == "nonfinite":
        timing["mean_step_ms"] = float("inf")
    elif case == "mismatch":
        timing["steps_ms"][0][1] = 11
    elif case == "mixed_timing":
        alt["timing"]["reference"] = timing
    cut = send(error=case == "is_error")
    with replay(rt.store.root, rt.session, **cut) as sim:
        guard = sim.rt.research_guard = Mock()
        assert sim.restore_diagnostics() == []
        guard.note_window.assert_not_called()
        guard.note_diagnostic.assert_not_called()


def test_restore_legacy_common_window_with_no_timing(rt, alternate_trace):
    args, response, send = alternate_trace
    args.update(reference="measurement/ctrl@1", atol=0.0, rtol=0.0)
    response.pop("device_group")  # Older responses have neither device groups nor timing.
    scope = response.pop("alternate_window")["scope"]
    scope["compared_steps"] = dict(first=1, last=2)
    response["common_window"] = dict(
        diagnostic_only=True,
        observed=args["observed"],
        reference=args["reference"],
        scope=scope,
        numerical=dict(
            compared_fields=["samples"],
            metric="loss",
            max_error=0,
            updates=[dict(iteration=i, within_tolerance=True) for i in (1, 2)],
        ),
    )
    cut = send()
    with replay(rt.store.root, rt.session, **cut) as sim:
        guard = sim.rt.research_guard = ResearchGuard(sim.rt, None, lambda: "")
        assert sim.restore_diagnostics() == [cut["stop"] - 1]
        packet = guard.packet(sim.rt.store.heads("main"), "finish")
        [note] = packet["decisions"]["diagnostic_windows"]
        assert note["reference"] == args["reference"] and note["metric"] == "loss"
        assert "observed_mean_ms" not in note and "reference_mean_ms" not in note


@pytest.fixture
def common_trace(alternate_trace):
    from flagscale_agent.react.training.store import device_group

    args, response, send = alternate_trace
    args.update(reference="measurement/ctrl@1", atol=0, rtol=0)
    common = response["common_window"] = response.pop("alternate_window")
    scope = common["scope"]
    scope["compared_steps"] = dict(first=1, last=2)
    common["timing"].update(
        reference=dict(mean_step_ms=8, steps_ms=[[1, 11], [2, 5]]), observed_over_reference=7 / 8
    )
    common.update(
        reference=args["reference"],
        observed_device_group=response["device_group"],
        reference_device_group=device_group(["dev2"]),
        same_declared_devices=False,
        reference_performance=dict(first=1, last=2, count=2, mean_step_ms=8),
        observed_performance=common.pop("performance"),
        numerical=dict(
            metric="loss",
            compared_fields=["samples"],
            comparison=dict(scope["compared_steps"]),
            max_error=0,
            updates=[
                dict(iteration=i, within_tolerance=True, error=0, mismatched=[], tolerance=0)
                for i in (1, 2)
            ],
        ),
    )
    return args, response, send


def test_restore_checked_common_window_from_current_measurements(rt, common_trace):
    args, response, send = common_trace
    cut = send()
    with replay(rt.store.root, rt.session, **cut) as sim:
        guard = sim.rt.research_guard = ResearchGuard(sim.rt, None, lambda: "")
        assert sim.restore_diagnostics() == [cut["stop"] - 1]
        [note] = guard.packet(sim.rt.store.heads("main"), "finish")["decisions"][
            "diagnostic_windows"
        ]
        assert note["reference"] == args["reference"] and note["same_declared_devices"] is False
        assert note["reference_device_group"] == response["common_window"]["reference_device_group"]
        assert note["observed_over_reference"] == 7 / 8
        assert (note["observed_mean_ms"], note["reference_mean_ms"]) == (7, 8)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("timing.observed.mean_step_ms", -1),
        ("timing.reference.mean_step_ms", float("nan")),
        ("timing.reference.steps_ms", [[1, 11], [2, 4]]),
        ("timing.observed.steps_ms", [[1, 10], [1, 4]]),
        ("observed_performance.mean_step_ms", 9),
        ("reference_performance.first", True),
        ("timing.observed_over_reference", 8 / 7),
        ("observed_device_group", "wrong"),
        ("reference_device_group", "wrong"),
        ("same_declared_devices", True),
        ("scope.reference", "measurement/other@1"),
        ("scope.total", 1),
        ("numerical.updates", []),
        ("numerical.max_error", 123),
        ("timing", None),
        ("reference_device_group", None),
        ("timing.reference", None),
        ("timing.observed_over_reference", None),
    ],
)
def test_restore_rejects_partial_and_inconsistent_common_windows(rt, common_trace, field, bad):
    from unittest.mock import Mock

    _, response, send = common_trace
    target = response["common_window"]
    *parts, key = field.split(".")
    for child in parts:
        target = target[child]
    if bad is None:
        del target[key]
    else:
        target[key] = bad
    cut = send()
    with replay(rt.store.root, rt.session, **cut) as sim:
        guard = sim.rt.research_guard = Mock()
        assert sim.restore_diagnostics() == []
        guard.note_diagnostic.assert_not_called()


def test_restore_rejects_a_superseded_common_window(rt, common_trace):
    from unittest.mock import Mock

    _, _, send = common_trace
    revised = send(revised=True)
    with replay(rt.store.root, rt.session, **revised) as sim:
        sim.rt.research_guard = Mock()
        assert sim.restore_diagnostics() == []


def test_restore_does_not_downgrade_a_modern_window_without_group_fields(rt, common_trace):
    from unittest.mock import Mock

    _, response, send = common_trace
    response.pop("device_group")
    for k in ("observed_device_group", "reference_device_group", "same_declared_devices"):
        response["common_window"].pop(k)
    cut = send()
    with replay(rt.store.root, rt.session, **cut) as sim:
        sim.rt.research_guard = Mock()
        assert sim.restore_diagnostics() == []


def test_background_in_replay_never_spawns_or_accesses_live_jobs(rt, trace, monkeypatch):
    stop, _ = trace
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("external execution"))
    calls = []
    with replay(rt.store.root, rt.session, stop=stop, revision=1) as sim:
        flow = sim.background(lambda *args: calls.append(args) or "provisional")
        ref = sim.rt.store.record("main", "profile", "local", {"role": "main", "action": "step"})
        for _ in range(3):
            flow.deliver([sim.rt.store.lookup(ref)], {}, True)
        assert len(calls) == 1 and calls[0][0] == "researcher"
        assert list(calls[0][2]) == [ref, "workflow/research@1"]
        status = json.loads(sim.call("research", {"action": "workflow"}))
        assert status["investigations"][0]["worker_status"] == "SIMULATED"
        assert "provisional" in status["unaddressed"][0]["summary"]
        assert not rt.store.history("workflow/research")
