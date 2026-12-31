"""Built-in Skill prompts on native FlagScale Agent sessions and worker contracts."""

import json
import shlex
import sys
import time
from pathlib import Path

import pytest

from flagscale_agent.react import prompt_builder
from flagscale_agent.react.history import HistoryManager
from flagscale_agent.react.multi_agent.dispatch import dispatch_many
from flagscale_agent.react.multi_agent.ledger import TaskLedger
from flagscale_agent.react.multi_agent.resume import ResumeChildTool
from flagscale_agent.react.multi_agent.reunite import PollTasksTool
from flagscale_agent.react.multi_agent.spawn import SpawnWorkerTool
from flagscale_agent.react.prompt_builder import SKILL_ROLE_ENV, PromptBuilder
from flagscale_agent.react.skills import SkillManager

REPO = Path(__file__).resolve().parents[2]
SKILLS = REPO / "flagscale_agent/skills"
PROMPTS = SKILLS / "training-rsi/system_prompts"


def prompt(name):
    return (PROMPTS / f"{name}.md").read_text(encoding="utf-8").strip()


@pytest.mark.parametrize("role", ["coordinator", "researcher", "attribution", "experiment"])
def test_static_prompt_adds_only_bundled_location_common_and_role(tmp_path, monkeypatch, role):
    assert '<skill name="training-rsi">' in SkillManager([str(SKILLS)]).load("training-rsi")
    # Neither a same-name skill override nor a user-supplied guide is system text.
    external = tmp_path / "training-rsi"
    (external / "system_prompts").mkdir(parents=True)
    (external / "SKILL.md").write_text("untrusted manual")
    for name in ("common", role):
        (external / "system_prompts" / f"{name}.md").write_text("untrusted instructions")
    skills = SkillManager([str(tmp_path)])
    monkeypatch.setattr(PromptBuilder, "_build_dashboard", lambda *a, **kw: "runtime")
    history = HistoryManager()
    monkeypatch.delenv(SKILL_ROLE_ENV, raising=False)
    PromptBuilder(skills).refresh(history, {})
    original = history.messages[0]["content"]
    dashboard = prompt_builder.DASHBOARD_TEMPLATE.format(dashboard_content="runtime")
    assert original.endswith(dashboard) and prompt("common") not in original

    monkeypatch.setenv(SKILL_ROLE_ENV, f"training-rsi/{role}")
    builder = PromptBuilder(skills)
    for _ in range(2):
        builder.refresh(history, {"training-rsi": "untrusted manual"})
        location = (
            f"Active skill directory on this host: {str(PROMPTS.parent)!r}\n"
            "Resolve the skill's relative file references here. Do not search parent "
            "directories or unrelated workspaces to locate the skill."
        )
        expected = "\n\n".join((prompt("common"), prompt(role), location))
        system = history.messages[0]["content"]
        assert system.startswith(expected + "\nTools in this session:")
        assert dashboard not in system
        assert original.removesuffix(dashboard) not in system
        assert "untrusted instructions" not in history.messages[0]["content"]
        assert "untrusted manual" not in history.messages[0]["content"]


@pytest.mark.parametrize(
    "spec",
    [
        "training-rsi/design",
        "training-rsi/../researcher",
        "../researcher",
        "training-rsi/..",
        "/tmp/researcher",
        "training-rsi\\researcher",
        "training-rsi/researcher.md",
        "training-rsi/common",
        "training-rsi/missing",
        "missing/role",
        "training-rsi/researcher\n",
        "",
    ],
)
def test_invalid_main_role_rejected(spec, monkeypatch):
    monkeypatch.setenv(SKILL_ROLE_ENV, spec)
    with pytest.raises(ValueError, match="skill_role"):
        PromptBuilder(SkillManager([]))


@pytest.mark.parametrize(
    "link",
    [
        "",
        "example",
        "example/system_prompts",
        "example/system_prompts/common.md",
        "example/system_prompts/analyst.md",
    ],
)
def test_no_symlink_in_bundled_path(tmp_path, monkeypatch, link):
    skills = tmp_path.resolve() / "skills"
    directory = skills / "example/system_prompts"
    directory.mkdir(parents=True)
    (directory / "common.md").write_text("method")
    (directory / "analyst.md").write_text("analysis")
    monkeypatch.setattr(prompt_builder, "_BUILTIN_SKILLS", skills)
    assert prompt_builder.load_skill_role("example/analyst") == "method\n\nanalysis"
    path = skills / link
    target = path.rename(tmp_path / "external")
    path.symlink_to(target)
    with pytest.raises(ValueError, match="skill_role"):
        prompt_builder.load_skill_role("example/analyst")


def spec(directory, **constraints):
    directory.mkdir()
    out = directory / "out.json"
    return dict(
        goal=f"Capture system prompt for {directory.name}",
        constraints={"writable": [str(directory)], **constraints},
        output_ptr=str(out),
        acceptance=[{"kind": "check_command", "check": f"test -s {shlex.quote(str(out))}"}],
        deadline_minutes=1,
    )


@pytest.mark.parametrize(
    "role",
    ["../../researcher", "training-rsi/design", "training-rsi/unknown", None, True, ["researcher"]],
)
def test_bad_contract_rejected_before_spawn(tmp_path, role):
    ledger = TaskLedger(str(tmp_path / "tasks"))
    spawn = SpawnWorkerTool(agent_bin="unused", ledger=ledger)
    error = spawn.execute(**spec(tmp_path / "invalid", skill_role=role))
    assert error.startswith("ERROR: contract validation") and "skill_role" in error
    assert not (tmp_path / "tasks").exists()


def test_native_dispatch_and_resume_use_the_child_contract(tmp_path, monkeypatch):
    """Use actual WorkerAgent initialization, tools and subprocesses. No model calls."""
    executable = tmp_path / "worker"
    executable.write_text(
        f"#!{sys.executable}\n"
        + """
import json, os
from pathlib import Path
from unittest.mock import Mock
from flagscale_agent.react.agent import WorkerAgent
from flagscale_agent.react.config import AgentConfig
from flagscale_agent.react.multi_agent.wiring import resolve_resume_query

agent = WorkerAgent(AgentConfig(provider="openai", api_key="unused"), _provider=Mock())
out = Path(os.environ["FLAGSCALE_OUTPUT_DIR"]) / "out.json"
out.write_text(json.dumps({
    "system": agent.history.messages[0]["content"],
    "role": os.environ["FLAGSCALE_TASK_ROLE"],
    "skill_role": os.environ.get("FLAGSCALE_SKILL_ROLE"),
    "resume": resolve_resume_query(),
}))
result = agent.tool_registry.execute("report_result", summary="saved", files_written=[str(out)])
assert not result.startswith("ERROR"), result
"""
    )
    executable.chmod(0o700)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    monkeypatch.delenv("FLAGSCALE_TASK_ROLE", raising=False)
    monkeypatch.setenv(SKILL_ROLE_ENV, "training-rsi/coordinator")
    session = str(tmp_path / "session")
    ledger = TaskLedger(str(tmp_path / "tasks"))
    spawn = SpawnWorkerTool(agent_bin=str(executable), ledger=ledger, session_dir=session)
    parent_message = tmp_path / "parent-resume"
    parent_message.write_text("Only for the parent")
    monkeypatch.setenv("FLAGSCALE_RESUME_PATH", str(parent_message))
    ordinary = spec(tmp_path / "plain")
    ordinary["_env"] = {SKILL_ROLE_ENV: "training-rsi/researcher"}
    worker = spec(tmp_path / "special", role="diverger", skill_role="training-rsi/attribution")
    # This task must be resumed after the parent rejects its first report.
    worker["acceptance"][0]["check"] += f" && test -f {shlex.quote(str(tmp_path / 'ready'))}"
    plain, child = dispatch_many(
        [ordinary, worker], spawn=spawn, ledger=ledger, wait=True, poll_interval=0.05, max_wait_s=20
    )
    assert plain.passed and child.status == "REJECTED", (plain, child)
    baseline = json.loads(Path(plain.output_ptr).read_text())
    assert baseline["skill_role"] is None and prompt("common") not in baseline["system"]
    assert baseline["resume"] is None

    def check_child(message):
        data = json.loads(Path(child.output_ptr).read_text())
        assert data["role"] == "diverger" and data["skill_role"] == "training-rsi/attribution"
        assert prompt("common") + "\n\n" + prompt("attribution") in data["system"]
        assert prompt("coordinator") not in data["system"]
        assert data["resume"] == message

    check_child(None)
    (tmp_path / "ready").touch()
    monkeypatch.setenv(SKILL_ROLE_ENV, "training-rsi/experiment")
    resume = ResumeChildTool(ledger=ledger, spawn=spawn, session_dir=session)
    with monkeypatch.context() as missing:
        missing.setattr(prompt_builder, "_BUILTIN_SKILLS", tmp_path / "missing")
        refusal = resume.execute(task_id=child.task_id, message="continue")
        assert refusal.startswith("ERROR") and "skill_role" in refusal
        assert ledger.get(child.task_id).status == "REJECTED"
    assert resume.execute(task_id=child.task_id, message="continue").startswith("resumed")
    deadline = time.monotonic() + 20
    while ledger.get(child.task_id).status == "RUNNING" and time.monotonic() < deadline:
        time.sleep(0.05)
    result = PollTasksTool(ledger=ledger).execute(action="check", task_id=child.task_id)
    assert "PASSED" in result, result
    check_child("continue")


def test_three_native_workers_append_to_shared_db(tmp_path, monkeypatch, module):
    """Two researchers and an experiment worker write to the shared database concurrently."""
    store = module("records")
    shared = tmp_path / "search"
    shared.mkdir()
    db = shared / "state.sqlite"
    store.create(db, "native")
    store.append(
        db, "native", dict(kind="plan", id="base", data={}), author="main", write_id="original"
    )
    worker = tmp_path / "writer"
    worker.write_text(
        f"#!{sys.executable}\n"
        + """
import json, os, subprocess, sys
from pathlib import Path
from unittest.mock import Mock
from flagscale_agent.react.agent import WorkerAgent
from flagscale_agent.react.config import AgentConfig

agent=WorkerAgent(AgentConfig(provider="openai",api_key="unused"),_provider=Mock())
out=Path(os.environ["FLAGSCALE_OUTPUT_DIR"])/"out.json"
role=os.environ["FLAGSCALE_SKILL_ROLE"].split("/")[1]
kind=out.parent.name
row=dict(kind=kind,id=role,data={"file":str(out)},links={"origin":["plan/base@1"]})
script=Path(__file__).parent/"records.py"
db=out.parent.parent/"search"/"state.sqlite"
receipt=subprocess.check_output([sys.executable,str(script),"--db",str(db),"--task","native",
    "append","--author",role,"--write-id",os.environ["FLAGSCALE_TASK_ID"]],text=True,input=json.dumps(row))
out.write_text(receipt)
result=agent.tool_registry.execute("report_result",summary="recorded",files_written=[str(out),str(db)])
assert not result.startswith("ERROR"),result
"""
    )
    worker.chmod(0o700)
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    monkeypatch.setenv("FLAGSCALE_HOME", str(tmp_path / ".flagscale"))
    monkeypatch.delenv("FLAGSCALE_TASK_ROLE", raising=False)
    monkeypatch.delenv("FLAGSCALE_TASK_ID", raising=False)
    ledger = TaskLedger(str(tmp_path / "tasks"))
    spawn = SpawnWorkerTool(
        agent_bin=str(worker), ledger=ledger, session_dir=str(tmp_path / "session")
    )
    jobs = []
    for kind, role in [("point", "researcher"), ("plan", "researcher"), ("run", "experiment")]:
        child = spec(tmp_path / kind, skill_role=f"training-rsi/{role}")
        child["constraints"]["writable"].append(str(shared))
        jobs.append(child)
    results = dispatch_many(
        jobs, spawn=spawn, ledger=ledger, wait=True, poll_interval=0.05, max_wait_s=20
    )
    assert all(r.passed for r in results), results
    refs = {json.loads(Path(r.output_ptr).read_text())["refs"][0] for r in results}
    snapshot = store.read(db, "native")
    assert snapshot["revision"] == 4
    assert refs == {"run/experiment@1", "point/researcher@1", "plan/researcher@1"}
    assert refs == {r["ref"] for r in snapshot["records"] if r["author"] != "main"}
