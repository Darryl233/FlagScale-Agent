"""An investigation update can yield a shell wait without consuming either receipt."""

import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from .test_runtime import rt as rt
from flagscale_agent.react.multi_agent.contract import Contract
from flagscale_agent.react.multi_agent.report_result import ReportResultTool
from flagscale_agent.react.tools import ToolRegistry, shell
from flagscale_agent.react.training.profile import training_tools
from flagscale_agent.react.training.runtime import TrainingRuntime


@pytest.fixture(params=["wait", "wait_any"])
def waiting(request, monkeypatch):
    # Keep the real background-job cursors and registry, without spawning or touching any process.
    registry = shell._JobRegistry()
    monkeypatch.setattr(shell, "_JOB_REGISTRY", registry)
    clock = SimpleNamespace(now=0.0, on_tick=None)

    def sleep(seconds):
        clock.now += seconds
        if clock.on_tick:
            notify, clock.on_tick = clock.on_tick, None
            notify()

    monkeypatch.setattr(shell, "time", SimpleNamespace(time=lambda: clock.now, sleep=sleep))
    ids = []
    for i in range(2 if request.param == "wait_any" else 1):
        proc = Mock()
        proc.poll.return_value = None
        key = registry.add("probe", proc, [f"output-{i}"], [f"error-{i}"], Mock(), Mock(), 0)
        registry.get(key).queue_event(f"event-{i}")
        ids.append(key)
    args = dict(job_id=ids[0]) if len(ids) == 1 else dict(job_ids=ids)
    return clock, registry.all(), dict(action=request.param, **args)


def tools():
    original = ToolRegistry()
    original.register(shell.ShellJobsTool())
    return original


def test_incoming_evidence_wakes_wait_preserving_all_outputs_and_both_cursors(rt, waiting):
    clock, jobs, args = waiting
    api = training_tools(tools(), rt)
    rt.store.record("main", "evidence", "self", {})
    rt.store.record("observer", "progress", "ongoing", {"status": "step"})
    rt.store.record("runtime", "worker", "starting", {"status": "RUNNING"})
    assert rt.shell_wait_update() is None

    def publish():
        rt.store.record("worker-a", "evidence", "trace", {"summary": "untrusted body"})

    clock.on_tick = publish
    answer = api.execute("shell_jobs", timeout=340, **args)
    ref = "evidence/trace@1"
    assert 0 < clock.now < 340 and ref in answer
    assert "untrusted body" not in answer and "evidence/self" not in answer
    for i, job in enumerate(jobs):
        assert job.job_id in answer and job.running
        assert shell._JOB_REGISTRY.get(job.job_id) is job
        job.proc.kill.assert_not_called()
        job.t_out.join.assert_not_called()
        job.t_err.join.assert_not_called()
        poll = api.execute("shell_jobs", action="poll", job_id=job.job_id)
        assert all(f"{label}-{i}" in poll for label in ("output", "error", "event"))
    # The loop, not the waiting tool, controls delivery and acknowledgement.
    history = []
    batch = rt.deliver(history)
    assert ref in history[-1]["content"] and rt.store.delivery(ref, "main") == {"main": []}
    rt.acknowledge(batch)
    assert rt.store.delivery(ref, "main") == {"main": ["main"]}
    assert rt.shell_wait_update() is None
    revised = rt.store.record("worker-a", "evidence", "trace", {}, expected=1)
    notice = rt.shell_wait_update()
    assert revised in notice and ref not in notice


@pytest.mark.parametrize("kind", ["point", "profile"])
def test_pending_review_in_wait_batch_is_delivered_once_outside_tool(rt, waiting, kind):
    from flagscale_agent.react.training.research_guard import ResearchGuard

    clock, jobs, args = waiting
    observer = Mock(return_value=None, last_error=None)
    rt.research_guard = ResearchGuard(rt, observer, task=lambda: "Check evidence")
    api = training_tools(tools(), rt)
    ref = rt.store.record("main", kind, "finding", {"title": "untrusted"})
    result = api.execute("shell_jobs", timeout=200, **args)
    assert ref in result and "untrusted" not in result and clock.now == 0
    assert all(job.running for job in jobs)
    observer.assert_not_called()
    batch = rt.deliver([])
    rt.acknowledge(batch)
    assert rt.shell_wait_update() is None
    rt.deliver([])
    observer.assert_called_once()


def test_exit_during_callback_takes_precedence_over_notification(waiting):
    clock, jobs, args = waiting
    tool = shell.ShellJobsTool()

    def finish():
        jobs[0].proc.poll.return_value = 0
        return "settled/other@1"

    tool.wait_update = finish
    answer = tool.execute(timeout=10, **args)
    assert "settled/other" not in answer and "output-0" in answer
    assert shell._JOB_REGISTRY.get(jobs[0].job_id) is None and clock.now < 10
    for job in jobs[1:]:
        assert shell._JOB_REGISTRY.get(job.job_id) is job and job.running


def test_notification_failure_keeps_timeout_and_health_checks(waiting):
    clock, jobs, args = waiting
    tool = shell.ShellJobsTool()
    tool.wait_update = Mock(side_effect=sqlite3.OperationalError("unavailable"))
    tool._health_tick = Mock(wraps=tool._health_tick)
    answer = tool.execute(timeout=3, **args)
    assert clock.now == 3 and "3s" in answer and "unavailable" not in answer
    assert tool.wait_update.called and tool._health_tick.called
    for job in jobs:
        assert job.running and shell._JOB_REGISTRY.get(job.job_id) is job


def test_native_report_without_evidence_wakes_main_and_acceptance_is_a_separate_update(
    rt, monkeypatch, waiting
):
    clock, _, args = waiting
    original = tools()
    main = training_tools(original, rt)
    assert main.get("shell_jobs") is not original.get("shell_jobs")
    assert original.get("shell_jobs").wait_update is None
    report = rt.store.root / "search" / "result.txt"
    contract = Contract.build(
        goal="inspect the current observation",
        constraints=dict(role="attribution", investigation="trace", writable=[str(report.parent)]),
        acceptance=[{"check": "test -s result.txt"}],
        output_ptr=str(report),
    )
    env = rt.child_env(contract)
    rt.ledger.create(contract)
    rt.ledger.transition(contract.id, "RUNNING")
    rt.acknowledge(rt.deliver([]))
    report.write_text("observation", encoding="utf-8")
    with monkeypatch.context() as child:
        for name, value in env.items():
            child.setenv(name, value)
        child.setenv("FLAGSCALE_TASK_ID", contract.id)
        worker = TrainingRuntime(rt.store.root / contract.id)
        assert training_tools(original, worker).get("shell_jobs").wait_update is None
        result = ReportResultTool(ledger=rt.ledger).execute(summary="unverified report")
        assert "REPORTED" in result
    answer = main.execute("shell_jobs", timeout=340, **args)
    ref = rt.store.current(f"worker/{contract.id}")
    assert clock.now < 340 and ref in answer and "unverified report" not in answer
    assert rt.store.lookup(ref)["data"]["status"] == "REPORTED"
    assert any(item["ref"] == ref for item in rt.pending())
    rt.acknowledge(rt.deliver([]))
    assert rt.shell_wait_update() is None
    rt.ledger.transition(contract.id, "DONE")
    notice = rt.shell_wait_update()
    done = rt.store.current(f"worker/{contract.id}")
    assert done != ref and done in notice and rt.store.lookup(done)["data"]["status"] == "DONE"


@pytest.mark.parametrize("kind", ["settled", "observation_lost"])
def test_terminal_observations_wake_without_implying_a_successful_run(rt, kind):
    ref = rt.store.record("observer", kind, "job", {"status": "unknown"})
    assert ref in rt.shell_wait_update()
    assert rt.store.delivery(ref, "main") == {"main": []}


def test_unseen_report_and_acceptance_wake_only_for_the_current_version(rt):
    store = rt.store
    original = store.record("runtime", "worker", "audit", {"status": "REPORTED"})
    accepted = store.record("runtime", "worker", "audit", {"status": "DONE"}, expected=1)
    before = store.record("audit", "evidence", "timing", {"summary": "first"})
    corrected = store.record("audit", "evidence", "timing", {"summary": "revised"}, expected=1)
    notice = rt.shell_wait_update()
    assert accepted in notice and corrected in notice
    assert original not in notice and before not in notice
    assert {row["ref"] for row in rt.pending()} == {original, accepted, before, corrected}


def test_resumed_worker_does_not_wake_for_superseded_terminal_receipt(rt):
    store = rt.store
    rejected = store.record("runtime", "worker", "resumed", {"status": "REJECTED"})
    running = store.record("runtime", "worker", "resumed", {"status": "RUNNING"}, expected=1)
    assert rt.shell_wait_update() is None
    assert {row["ref"] for row in rt.pending()} == {rejected, running}
    final = store.record("runtime", "worker", "resumed", {"status": "DONE"}, expected=2)
    notice = rt.shell_wait_update()
    assert final in notice and rejected not in notice and running not in notice
