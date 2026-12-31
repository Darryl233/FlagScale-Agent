"""A worker conversation persists across distinct, independently accepted tasks."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from flagscale_agent.react.agent import WorkerAgent
from flagscale_agent.react.config import AgentConfig
from flagscale_agent.react.multi_agent.dispatch import _live_records
from flagscale_agent.react.multi_agent.ledger import DONE, FAILED, TaskLedger
from flagscale_agent.react.multi_agent.resume import ResumeChildTool, session_busy
from flagscale_agent.react.multi_agent.spawn import SpawnWorkerTool, _Watchdog
from flagscale_agent.react.multi_agent.wiring import CONTINUE_SESSION_ENV
from flagscale_agent.react.session import acquire_session_lock, release_session_lock


@pytest.fixture
def parent(tmp_path, monkeypatch):
    ledger = TaskLedger(str(tmp_path / "tasks"))
    home = str(tmp_path / "parent")
    spawn = SpawnWorkerTool(ledger=ledger, session_dir=home)
    envs = []

    def launch(argv, **kwargs):
        envs.append(kwargs["env"])
        return SimpleNamespace(pid=12345)

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(_Watchdog, "start", lambda self: None)
    monkeypatch.delenv("FLAGSCALE_TRAINING_SESSION", raising=False)
    monkeypatch.delenv("FLAGSCALE_SKILL_ROLE", raising=False)
    # Only the runtime and Popen are doubles. Reuse the first task's session.
    spawn.training = SimpleNamespace(
        child_env=lambda c: {"FLAGSCALE_SESSION_ID": envs[0]["FLAGSCALE_TASK_ID"] if envs else c.id}
    )

    def ask(name, issue="latency"):
        folder = tmp_path / name
        folder.mkdir()
        return spawn.execute(
            goal=name,
            constraints=dict(role="researcher", investigation=issue, writable=[str(folder)]),
            acceptance=[dict(check="test -s output")],
            output_ptr=str(folder / "output"),
            deadline_minutes=5,
        )

    assert ask("first").startswith("spawned")
    sid = envs[0]["FLAGSCALE_TASK_ID"]
    folder = Path(home) / "subagents" / sid
    return SimpleNamespace(
        ledger=ledger, home=home, spawn=spawn, ask=ask, envs=envs, sid=sid, folder=folder
    )


def run_worker(monkeypatch, env, respond):
    with monkeypatch.context() as scoped:
        for key, value in env.items():
            if key.startswith("FLAGSCALE_"):
                scoped.setenv(key, value)
        agent = WorkerAgent(AgentConfig(api_key="unused"), _provider=Mock())
        try:
            agent._react_loop = lambda: respond(agent)
            agent._run_single_shot(env["FLAGSCALE_CONTRACT_PATH"])
        finally:
            # Model a real process exit, with no subsequent atexit write.
            agent._save_conversation = lambda **kwargs: None
            release_session_lock(agent._session_lock_fd)


def test_new_contract_keeps_prior_work_and_retry_in_one_session(parent, monkeypatch):
    p = parent

    def first(agent):
        agent.history.append(dict(role="assistant", content="earlier finding"))
        p.ledger.write_result(p.sid, dict(summary="earlier finding"))

    run_worker(monkeypatch, p.envs[0], first)
    p.ledger.transition(p.sid, DONE)
    assert p.ask("second").startswith("spawned")
    second = p.envs[1]["FLAGSCALE_TASK_ID"]
    assert second != p.sid == p.envs[1][CONTINUE_SESSION_ENV]
    assert p.spawn.recorded_worker_log_path(second) == p.folder / "worker.log"
    assert not (p.folder.parent / second).exists()
    assert (p.folder / "worker.log").read_text().count("# task_id:") == 2

    def followup(agent):
        active = agent.history.get_messages()
        assert any(m["content"] == "earlier finding" for m in active)
        old = next(m for m in active if m.get("_worker_contract") == p.sid)
        assert not old.get("_pin") and p.ledger.get(p.sid).output_ptr not in old["content"]
        assert p.ledger.get(second).output_ptr in agent._mech_original_task()
        assert p.ledger.get(p.sid).output_ptr not in agent._mech_last_user_turn()
        assert active[-1]["_worker_contract"] == second
        assert agent.task_plan._dir == str(p.folder / "plans" / second)
        assert p.ledger.read_result(second) is None
        agent.history.append(dict(role="assistant", content="need clarification"))

    run_worker(monkeypatch, p.envs[1], followup)
    assert p.ledger.get(second).status == FAILED
    resume = ResumeChildTool(ledger=p.ledger, session_dir=p.home, spawn=p.spawn)
    assert "not resumable" in resume.execute(task_id=p.sid, message="retry")
    assert resume.execute(task_id=second, message="clarification").startswith("resumed")
    assert Path(p.envs[-1]["FLAGSCALE_RESUME_PATH"]).parent == p.folder

    def retry(agent):
        assert agent.history.messages[-1]["content"] == "clarification"
        assert any(m["content"] == "need clarification" for m in agent.history.messages)
        p.ledger.write_result(second, dict(summary="corrected finding"))

    run_worker(monkeypatch, p.envs[-1], retry)
    p.ledger.transition(second, DONE)
    assert p.ledger.read_result(p.sid)["summary"] == "earlier finding"
    assert p.ledger.read_result(second)["summary"] == "corrected finding"
    audit = json.loads((p.folder / "conversation_full.json").read_text())["messages"]
    assert [m["_worker_contract"] for m in audit if "_worker_contract" in m] == [p.sid, second]
    assert any(p.ledger.get(p.sid).output_ptr in str(m["content"]) for m in audit)
    records, _ = _live_records(dict(task_ids=[second], session_dir=p.home), p.ledger)
    assert records[0].log_path == str(p.folder / "worker.log")

    assert p.ask("third").startswith("spawned")
    third = p.envs[-1]["FLAGSCALE_TASK_ID"]

    def last(agent):
        assert third != second != p.sid == agent._session_id
        assert "earlier finding" in str(agent.history.messages)
        assert "need clarification" in str(agent.history.messages)
        assert p.ledger.get(second).output_ptr not in agent._mech_original_task()
        assert p.ledger.get(third).output_ptr in agent._mech_original_task()
        assert (
            len([m for m in agent.history.messages if m.get("_worker_contract") and m.get("_pin")])
            == 1
        )
        p.ledger.write_result(third, dict(summary="done"))

    run_worker(monkeypatch, p.envs[-1], last)
    p.ledger.transition(third, DONE)
    assert p.ledger.read_result(third)["summary"] == "done"


def test_invalid_or_busy_session_never_falls_back_to_new_directory(parent, monkeypatch):
    p = parent
    p.ledger.transition(p.sid, DONE)
    assert "missing history" in p.ask("missing")
    assert "different parent" in p.ask("other", issue="different")
    fd = acquire_session_lock(str(p.folder))
    try:
        assert session_busy(p.home, p.sid)
        (p.folder / ".session.lock").write_text("")
        assert session_busy(p.home, p.sid)
        monkeypatch.setattr("flagscale_agent.react.multi_agent.spawn.WATCH_INTERVAL", 0)
        assert "still busy" in p.ask("locked")
    finally:
        release_session_lock(fd)
    assert not session_busy(p.home, p.sid)
    assert len(p.envs) == 1
    history = p.folder / "conversation.json"
    history.write_text('{"session_id":"unrelated","messages":[]}')
    assert p.ask("broken").startswith("spawned")
    with pytest.raises(ValueError, match="mismatched worker conversation"):
        run_worker(monkeypatch, p.envs[-1], lambda agent: pytest.fail("ran in a new context"))
    assert json.loads(history.read_text())["session_id"] == "unrelated"
