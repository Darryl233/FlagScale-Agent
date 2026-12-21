"""FlagScale ReAct sessions and contract dispatch for the TrainingRSI skill."""

from __future__ import annotations

import json
import os
import shlex
import sys
import time
from pathlib import Path

from .state import digest, encode, publish, read
from .task import require

SKILL = Path(__file__).resolve().parents[2]
WORKER = SKILL / "scripts/worker.py"
ROLES = ("coordinator", "attribution", "design", "experiment")


def messages(view):
    role = view["role"]
    require(role in ROLES, "unknown TrainingRSI role")
    prompts = SKILL / "system_prompts"
    system = "\n\n".join(
        (prompts / f"{name}.md").read_text(encoding="utf-8").strip() for name in ("common", role)
    )
    guide = (SKILL / "references/decisions.md").read_text(encoding="utf-8")
    intro, *sections = guide.split("\n## ")
    guides = dict(section.split("\n", 1) for section in sections)
    require(set(guides) == set(ROLES), "incomplete skill decision guide")
    request = f"{intro}\n## {role}\n{guides[role]}\n本轮只读快照\n{encode(view)}"
    return [{"role": "system", "content": system}, {"role": "user", "content": request}]


def role_registry(manager, files, drafts):
    """Use native tools, scoped to the contract's evidence and private module copies."""
    from flagscale_agent.react.tools import ToolRegistry
    from flagscale_agent.react.tools.edit_file import EditFileTool
    from flagscale_agent.react.tools.load_skill import LoadSkillTool
    from flagscale_agent.react.tools.read_file import ReadFileTool
    from flagscale_agent.react.tools.shell import ShellTool

    class ScopedRegistry(ToolRegistry):
        def execute(self, tool_name, **kwargs):
            if tool_name in ("read_file", "edit_file"):
                name = kwargs.get("path")
                allowed = drafts if tool_name == "edit_file" else files
                if not isinstance(name, str) or name not in allowed:
                    return "ERROR: use a listed evidence or draft name"
                kwargs["path"] = str(allowed[name])
            if tool_name == "shell":
                # Rebuild the command from literals. Never pass model shell syntax through.
                try:
                    args = shlex.split(str(kwargs.get("command", "")))
                except ValueError:
                    return "ERROR: expected grep 'literal' file_name"
                if len(args) != 3 or args[0] != "grep" or args[2] not in files:
                    return "ERROR: supported command: grep 'literal' file_name"
                kwargs = dict(
                    command=shlex.join(
                        ["grep", "-nF", "-m", "40", "--", args[1], str(files[args[2]])]
                    )
                )
            return super().execute(tool_name, **kwargs)

    registry = ScopedRegistry()
    registry.register(LoadSkillTool(manager))
    registry.register(ReadFileTool())
    registry.register(ShellTool())
    if drafts:
        registry.register(EditFileTool())
    return registry


def react(view, cfg, directory, provider=None):
    """A native WorkerAgent turn may invoke tools repeatedly before committing its answer."""
    from flagscale_agent.react.agent import WorkerAgent
    from flagscale_agent.react.skills import SkillManager

    system, request = messages(view)
    manager = SkillManager(cfg.skill_dirs)
    files = {name: Path(path) for name, path in view.get("files", {}).items()}
    drafts = {}
    if view["role"] == "design":
        for module in view["editable_modules"]:
            name = f"draft/{module}"
            path = directory / "drafts" / f"{module}.py"
            publish(path, files[f"source/{module}"].read_text(encoding="utf-8"))
            drafts[name] = files[name] = path

    class SkillAgent(WorkerAgent):
        answer = None

        def _refresh_system_prompt(self, *args, **kwargs):
            self.history.set_system_prompt(system["content"])

        def _on_kernel_response(self, response):
            self.answer = None if response.get("tool_calls") else response.get("content")

    registry = role_registry(manager, files, drafts)
    worker = SkillAgent(cfg, _provider=provider, _tool_registry=registry, _skill_manager=manager)
    worker.history.append(request)
    worker._react_loop()
    answer = (worker.answer or "").strip()
    require(answer.endswith("[TASK_COMPLETE]"), "agent stopped without completing the decision")
    body = answer.removesuffix("[TASK_COMPLETE]").strip()
    decision = json.loads(body.removeprefix("```json").removesuffix("```").strip())
    require(
        isinstance(decision, dict)
        and isinstance(decision.get("reason"), str)
        and decision["reason"].strip(),
        "missing decision reason",
    )
    if "module" in decision:
        key = "draft/" + decision["module"]
        require(key in drafts, "module is not editable in this contract")
        decision["replacement"] = drafts[key].read_text(encoding="utf-8")
    return decision


class AgentPolicy:
    def __init__(self, root, provider):
        from flagscale_agent.react.config import AgentConfig

        cfg = AgentConfig.auto_load(**({} if provider == "configured" else {"provider": provider}))
        require(
            cfg.api_key,
            "model credentials required for autonomous search; configure FlagScale and resume",
        )
        self.root = root
        self.provider = provider

    def batch(self, views):
        """Independent investigations can run concurrently. The parent alone owns the devices."""
        from flagscale_agent.react.multi_agent.dispatch import poll_dispatch, start_dispatch_many
        from flagscale_agent.react.multi_agent.ledger import TaskLedger
        from flagscale_agent.react.multi_agent.spawn import SpawnWorkerTool

        requests = [digest(messages(v)) for v in views]
        base = self.root / "agents" / digest([self.provider, requests])
        directory = base
        attempt = 0
        while (directory / "failed.json").exists():
            attempt += 1
            directory = base / f"retry-{attempt}"
        ledger = TaskLedger(str(self.root / "ledger"))
        handle = directory / "dispatch.json"
        spawn = SpawnWorkerTool(
            agent_bin=str(WORKER), ledger=ledger, session_dir=str(self.root / "agents")
        )
        specs = []
        for i, (view, request_id) in enumerate(zip(views, requests)):
            path = directory / str(i)
            ctx = path / "context.json"
            out = path / "out/result.json"
            if not handle.exists():
                publish(ctx, view)
                out.parent.mkdir(exist_ok=True)
            specs.append(
                dict(
                    goal=f"TrainingRSI {view['role']} decision {view['id']}",
                    constraints=dict(
                        rsi_role=view["role"],
                        rsi_request=request_id,
                        provider=self.provider,
                        writable=[str(out.parent)],
                    ),
                    inputs=[dict(kind="path", value=str(ctx))],
                    output_ptr=str(out),
                    deadline_minutes=10,
                    _env={
                        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
                    },
                    acceptance=[
                        dict(
                            kind="check_command",
                            check=shlex.join([sys.executable, "-m", "json.tool", str(out)]),
                            cwd=str(path),
                        )
                    ],
                )
            )
        if handle.exists():
            job = read(handle)
        else:
            job = start_dispatch_many(specs, degree=len(specs), spawn=spawn, ledger=ledger)
            job = dict(job, owner=os.getpid(), deadline=time.time() + 620)
            publish(handle, job)
        while True:
            res = poll_dispatch(job["dispatch_id"], ledger=ledger)
            if res["state"] == "complete":
                break
            # The dispatch thread is lost if the original controller exited. Reunite
            # with the existing contracts; a partial poll alone is never acceptance.
            if job["owner"] != os.getpid() and res["state"] == "running":
                from flagscale_agent.react.multi_agent.reunite import check_result

                verdicts = [check_result(ledger, tid) for tid in res["task_ids"]]
                if all(not v.pending for v in verdicts):
                    res["records"] = [v.to_dict() for v in verdicts]
                    break
            if res["state"] != "running" or time.time() >= job["deadline"]:
                publish(directory / "failed.json", res)
                raise ValueError(f"agent did not complete: {handle}")
            time.sleep(1)
        if len(res["records"]) != len(views) or not all(r["passed"] for r in res["records"]):
            publish(directory / "failed.json", res)
        require(len(res["records"]) == len(views), "missing agent reports")
        results = []
        for spec, request_id, record in zip(specs, requests, res["records"]):
            require(record["passed"], f"worker result rejected: {record}")
            output = read(spec["output_ptr"])
            require(output["request_id"] == request_id, "worker returned stale decision")
            results.append(
                dict(
                    output["decision"],
                    dispatch_id=job["dispatch_id"],
                    contract_id=record["task_id"],
                )
            )
        return results


def worker_main(provider=None):
    from flagscale_agent.react.config import AgentConfig
    from flagscale_agent.react.multi_agent.ledger import TaskLedger
    from flagscale_agent.react.multi_agent.report_result import ReportResultTool
    from flagscale_agent.react.multi_agent.wiring import finalize_worker_if_no_report

    ledger = TaskLedger(os.environ["FLAGSCALE_TASKS_DIR"])
    try:
        contract = ledger.get(os.environ["FLAGSCALE_TASK_ID"]).contract
        view = read(contract.inputs[0]["value"])
        request_id = digest(messages(view))
        require(request_id == contract.constraints["rsi_request"], "skill or snapshot changed")
        mode = contract.constraints["provider"]
        cfg = AgentConfig.auto_load(**({} if mode == "configured" else {"provider": mode}))
        cfg.time_budget_sec = 600
        out = Path(contract.output_ptr)
        decision = react(view, cfg, out.parent, provider)
        publish(out, dict(request_id=request_id, decision=decision))
        report = ReportResultTool(ledger=ledger).execute(
            summary="Decision saved", claim={"goal_met": True}, files_written=[str(out)]
        )
        require(not report.startswith("ERROR"), report)
    finally:
        finalize_worker_if_no_report(ledger)
