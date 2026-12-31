"""A denied process-tree walk must not turn parent-only facts into tree measurements."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from flagscale_agent.react.tools import process_health as health, shell


@pytest.fixture
def partial(monkeypatch):
    parent = Mock()
    parent.status.return_value = "running"
    parent.is_running.return_value = True
    parent.cpu_percent.return_value = 7
    parent.memory_info.return_value = SimpleNamespace(rss=8 * 1024**2)
    parent.cpu_times.return_value = SimpleNamespace(user=2, system=1)
    parent.io_counters.return_value = SimpleNamespace(read_bytes=4, write_bytes=5)
    parent.children.side_effect = PermissionError("process enumeration denied")
    with monkeypatch.context() as patch:
        patch.setattr(health.psutil, "Process", lambda _: parent)
        sample = health.get_process_health(101)
    parent.children.assert_called_once_with(recursive=True)
    return sample


def test_denied_enumeration_preserves_measured_parent_fields(partial):
    assert partial["alive"] and not partial["zombie"]
    assert partial["cpu_percent"] == 7 and partial["cpu_time"] == 3
    assert partial["memory_mb"] == partial["memory_mb_parent"] == 8
    assert partial["io_bytes"] == 9
    assert partial["num_children"] is None and partial["children_alive"] is None


def test_partial_sample_neither_counts_idle_nor_implies_all_children_exited(partial):
    evaluator = shell._HealthEvaluator()
    sampler = Mock()
    visible = dict(partial, num_children=8, children_alive=7, memory_mb=240, cpu_time=99)
    sampler.latest.return_value = visible, 0, 1
    normal = evaluator.evaluate(sampler, [], [], 30)
    assert "whole process tree" in normal["activity"]
    for step in range(2, 16):
        sampler.latest.return_value = partial, 0, step
        tick = evaluator.evaluate(sampler, [], [], step * 30)
        assert tick["status"] == "ok" and not tick["should_kill"]
        assert "parent only" in tick["activity"] and "unknown" in tick["activity"]
        assert "whole" not in tick["activity"] and "0 of 0" not in tick["activity"]
        assert "dropped" not in tick["kill_reason"] and "idle" not in tick["kill_reason"]
        assert evaluator.idle_count == 0
    sampler.latest.return_value = visible, 0, 16
    resumed = evaluator.evaluate(sampler, [], [], 480)
    assert "CPU 7%" in resumed["activity"] and "whole process tree" in resumed["activity"]


@pytest.mark.parametrize("cause", ["partial", "zombie", "oom"])
def test_denied_enumeration_preserves_independent_hard_evidence(partial, cause):
    killed, reason = health.should_kill_process(
        210,
        False,
        7,
        dict(partial, zombie=cause == "zombie"),
        {"oom_killed": cause == "oom", "killed_count": 2 if cause == "oom" else 0},
        had_children=True,
        prev_num_children=8,
        mem_pressure=True,
        idle_count=health.IDLE_KILL_THRESHOLD,
    )
    assert killed is (cause != "partial")
    if not killed:
        assert "children dropped" not in reason and "frozen" not in reason


def test_foreground_judge_sees_the_scope_of_the_measurement(partial, monkeypatch):
    monkeypatch.setattr(health, "get_process_health", lambda _: partial)
    judge = Mock(return_value={"action": "continue"})
    tool = shell.ShellTool(remind_interval=1, health_judge_fn=judge)
    tool.execute(command="sleep 2", _quiet=True)
    assert judge.called
    for call in judge.call_args_list:
        activity = call.kwargs["activity"]
        assert "parent only" in activity and "unknown" in activity
        assert "whole" not in activity and "CPU 7%" in activity
