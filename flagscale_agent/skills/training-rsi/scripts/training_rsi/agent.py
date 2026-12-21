"""FlagScale ReAct sessions and contract dispatch for the TrainingRSI skill."""

from __future__ import annotations

import json
import os
import shlex
import sys
import time
from copy import copy
from hashlib import sha256
from pathlib import Path

from .isolation import evidence_file, isolated, local_path
from .state import digest, encode, publish, read
from .task import require

SKILL = Path(__file__).resolve().parents[2]
WORKER = SKILL / "scripts/worker.py"
ROLES = ("coordinator", "attribution", "design", "experiment")
TASK_GUIDES = {
    "h100_ssh": "references/h100.md",
    "ascend_pair": "references/experiments.md",
    "replay": "references/experiments.md",
}


def model_config(mode):
    """Keep the local model and endpoint when explicitly selecting the YAML provider."""
    from flagscale_agent.react.config import AgentConfig

    require(mode in ("configured", "openai", "anthropic"), "unsupported provider")
    cfg = AgentConfig.auto_load()
    if mode != "configured" and mode != cfg.provider:
        # Overriding a provider resets all three of key, base_url and model.
        cfg = AgentConfig.auto_load(provider=mode)
    return cfg


def system_files(role):
    require(role in ROLES, "unknown TrainingRSI role")
    return ("system_prompts/common.md", f"system_prompts/{role}.md")


def prompt_versions(role):
    return {name: sha256((SKILL / name).read_bytes()).hexdigest() for name in system_files(role)}


def task_guide(view):
    """Offer only the current backend's guide. Read its contents on tool use."""
    backend = view.get("backend") or view.get("cluster", {}).get("backend")
    name = TASK_GUIDES.get(backend)
    return {name: SKILL / name} if name else {}


def evidence(view, root):
    h100 = "h100_ssh" in (view.get("backend"), view.get("cluster", {}).get("backend"))
    boundary = root / "evidence" if h100 else root
    files = {
        name: evidence_file(boundary, Path(path)) for name, path in view.get("files", {}).items()
    }
    if h100:
        for name, path in files.items():
            require(path.relative_to(boundary).as_posix() == name, "evidence key mismatch")
    return files


def fingerprint(view, root, versions):
    files = {k: sha256(p.read_bytes()).hexdigest() for k, p in evidence(view, root).items()}
    return digest([messages(view), versions, files])


def messages(view):
    system = "\n\n".join(
        (SKILL / name).read_text(encoding="utf-8").strip() for name in system_files(view["role"])
    )
    guides = task_guide(view)
    if "files" in view or guides:
        keys = [*view.get("files", {}), *guides]
        view = dict(view, files={key: key for key in keys})
    return [{"role": "system", "content": system}, {"role": "user", "content": encode(view)}]


def role_registry(manager, files, drafts):
    """Seal both the registry and its individual tools to this contract."""
    from flagscale_agent.react.tools import ToolRegistry
    from flagscale_agent.react.tools.base import Tool
    from flagscale_agent.react.tools.edit_file import EditFileTool
    from flagscale_agent.react.tools.load_skill import LoadSkillTool
    from flagscale_agent.react.tools.read_file import ReadFileTool

    def allowed(name, paths):
        if not isinstance(name, str) or name not in paths:
            return None
        path = paths[name]
        try:
            return evidence_file(path.parent, path)
        except (ValueError, OSError):
            return None

    class Reader(ReadFileTool):
        description = "Read a listed snapshot or draft by its file key. Up to 500 lines."

        def execute(self, path, **kwargs):
            actual = allowed(path, files)
            if not actual:
                return "ERROR: use a listed evidence or draft name"
            return super().execute(path=str(actual), **kwargs).replace(str(actual), path)

    class Editor(EditFileTool):
        description = "Replace a literal string only in a private draft by its draft/ key."

        def execute(self, path, **kwargs):
            actual = allowed(path, drafts)
            if not actual:
                return "ERROR: use a listed draft name"
            return super().execute(path=str(actual), **kwargs).replace(str(actual), path)

    class LiteralSearch(Tool):
        # Preserve the Skill's grep interface without launching a shell, loading
        # a profile, expanding variables, or accepting any process options.
        name = "shell"
        description = "Search one listed file with grep 'literal' file_key. No other commands."
        parameters = dict(
            type="object", properties={"command": {"type": "string"}}, required=["command"]
        )

        def execute(self, command, **kwargs):
            try:
                args = shlex.split(command)
            except ValueError:
                args = []
            path = allowed(args[2], files) if len(args) == 3 and args[0] == "grep" else None
            if not path:
                return "ERROR: supported command: grep 'literal' file_name"
            matches = []
            with path.open(encoding="utf-8", errors="replace") as stream:
                for i, line in enumerate(stream, 1):
                    if args[1] in line:
                        matches.append(f"{i}:{line}")
                        if len(matches) == 40:
                            break
            return "".join(matches) or "No matches"

    class Guide(LoadSkillTool):
        description = "Load the bundled training-rsi operating guide only."

        def execute(self, name, **kwargs):
            if name != "training-rsi":
                return "ERROR: only training-rsi is available"
            # Ignore all user-configured skill roots, even a same-name override.
            return (SKILL / "SKILL.md").read_text(encoding="utf-8")

    class ScopedRegistry(ToolRegistry):
        def __init__(self):
            super().__init__()
            super().register(Guide(manager))
            super().register(Reader())
            super().register(LiteralSearch())
            if drafts:
                super().register(Editor())

        def register(self, tool):
            raise ValueError("TrainingRSI registry is sealed")

        def execute(self, tool_name, **kwargs):
            if tool_name not in self._tools:
                return "ERROR: unavailable in a TrainingRSI decision"
            return super().execute(tool_name, **kwargs)

    return ScopedRegistry()


def react(view, cfg, directory, provider=None, *, root=None, contract_id=None):
    """A native WorkerAgent turn may invoke tools repeatedly before committing its answer."""
    root = (root or directory).resolve()
    with isolated(root):
        # Native spawn owns this ID. Never accept a session path from agent.yaml.
        if contract_id:
            require(
                Path(contract_id).name == contract_id and contract_id != "..", "invalid contract ID"
            )
            session = local_path(root, root / "agents/subagents" / contract_id)
            os.environ["FLAGSCALE_SESSION_ROOT"] = str(session.parent)
            os.environ["FLAGSCALE_SESSION_ID"] = contract_id
        cfg = copy(cfg)
        cfg._config_path = None
        cfg.session_dir = None
        cfg.shell_env = {}
        cfg.skill_dirs = []
        return _turn(view, cfg, local_path(root, directory), provider, root)


def _turn(view, cfg, directory, provider, root):
    from flagscale_agent.react.agent import WorkerAgent
    from flagscale_agent.react.guard import GuardRegistry
    from flagscale_agent.react.guard.arg_type import ArgTypeGuard
    from flagscale_agent.react.guard.time_budget import TimeBudgetGuard
    from flagscale_agent.react.skills import SkillManager

    system, request = messages(view)
    manager = SkillManager([])
    files = evidence(view, root)
    files.update(task_guide(view))
    drafts = {}
    if view["role"] == "design":
        for module in view.get("editable_modules", []):
            require(all(part.isidentifier() for part in module.split(".")), "invalid draft module")
            name = f"draft/{module}"
            path = local_path(directory, directory / "drafts" / f"{module}.py")
            publish(path, files[f"source/{module}"].read_text(encoding="utf-8"))
            drafts[name] = files[name] = path

    class SkillAgent(WorkerAgent):
        answer = None

        def _register_tools(self):
            raise RuntimeError("TrainingRSI requires its scoped registry")

        def _build_kernel(self):
            # Generic workspace guards can open paths from tool arguments,
            # invoke validators or inject knowledge outside the contract.
            kernel = super()._build_kernel()
            guards = GuardRegistry()
            guards.register(ArgTypeGuard(tool_registry=self.tool_registry))
            guards.register(TimeBudgetGuard(stats_fn=self._task_budget_stats))
            kernel.deps.guard_registry = guards
            return kernel

        def _execute_tools(self, tool_calls):
            # Route even special calls (recall/evict) through the same boundary.
            if any(call["name"] == "edit_file" for call in tool_calls):
                # Native batches run concurrently. Preserve draft edits and
                # subsequent readbacks in the order the designer requested.
                results = []
                for call in tool_calls[:20]:
                    results.append(self._tool_executor.execute_single(call))
                    if call["name"] == "edit_file":
                        self._tool_call_cache.clear()
                return results + ["ERROR: batch limited to 20 calls"] * (
                    len(tool_calls) - len(results)
                )
            return self._tool_executor.execute_batch(tool_calls)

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
        decision["replacement"] = evidence_file(directory, drafts[key]).read_text(encoding="utf-8")
    return decision


class AgentPolicy:
    def __init__(self, root, provider):
        self.root = root.resolve()
        with isolated(self.root):
            cfg = model_config(provider)
        require(
            cfg.api_key,
            "model credentials required for autonomous search; configure FlagScale and resume",
        )
        self.provider = provider

    def batch(self, views):
        """Independent investigations can run concurrently. The parent alone owns the devices."""
        with isolated(self.root):
            return self._dispatch(views)

    def _dispatch(self, views):
        from flagscale_agent.react.multi_agent.dispatch import poll_dispatch, start_dispatch_many
        from flagscale_agent.react.multi_agent.ledger import TaskLedger
        from flagscale_agent.react.multi_agent.spawn import SpawnWorkerTool

        root = self.root

        class ScopedSpawn(SpawnWorkerTool):
            def _popen_kwargs(self, env, log_fh):
                options = super()._popen_kwargs(env, log_fh)
                options["cwd"] = local_path(root, Path(env["FLAGSCALE_OUTPUT_DIR"]))
                return options

        versions = [prompt_versions(v["role"]) for v in views]
        requests = [fingerprint(v, self.root, h) for v, h in zip(views, versions)]
        base = local_path(self.root, self.root / "agents" / digest([self.provider, requests]))
        directory = base
        attempt = 0
        while (directory / "failed.json").exists():
            attempt += 1
            directory = local_path(base, base / f"retry-{attempt}")
        ledger = TaskLedger(str(self.root / "ledger"))
        handle = directory / "dispatch.json"
        spawn = ScopedSpawn(
            agent_bin=str(WORKER), ledger=ledger, session_dir=str(self.root / "agents")
        )
        specs = []
        for i, (view, request_id) in enumerate(zip(views, requests)):
            path = local_path(self.root, directory / str(i))
            ctx = path / "context.json"
            out = local_path(self.root, path / "out/result.json")
            if not handle.exists():
                publish(ctx, view)
                out.parent.mkdir(exist_ok=True)
            specs.append(
                dict(
                    goal=f"TrainingRSI {view['role']} decision {view['id']}",
                    constraints=dict(
                        rsi_role=view["role"],
                        rsi_request=request_id,
                        prompt_versions=versions[i],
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
            job = read(evidence_file(directory, handle))
            require(job.get("requests") == requests, "stale dispatch handle")
        else:
            job = start_dispatch_many(specs, degree=len(specs), spawn=spawn, ledger=ledger)
            job = dict(job, owner=os.getpid(), deadline=time.time() + 620, requests=requests)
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
            output = read(evidence_file(self.root, Path(spec["output_ptr"])))
            require(output["request_id"] == request_id, "worker returned stale decision")
            require(
                output["prompt_versions"] == spec["constraints"]["prompt_versions"], "role changed"
            )
            results.append(
                dict(
                    output["decision"],
                    dispatch_id=job["dispatch_id"],
                    contract_id=record["task_id"],
                    request_id=request_id,
                    prompt_versions=output["prompt_versions"],
                )
            )
        return results


def worker_main(provider=None):
    from flagscale_agent.react.multi_agent.ledger import TaskLedger
    from flagscale_agent.react.multi_agent.report_result import ReportResultTool
    from flagscale_agent.react.multi_agent.wiring import finalize_worker_if_no_report

    ledger_path = Path(os.environ["FLAGSCALE_TASKS_DIR"])
    root = ledger_path.parent.resolve()
    ledger = TaskLedger(str(local_path(root, ledger_path)))
    try:
        contract = ledger.get(os.environ["FLAGSCALE_TASK_ID"]).contract
        view = read(evidence_file(root / "agents", Path(contract.inputs[0]["value"])))
        require(view["role"] == contract.constraints["rsi_role"], "wrong agent role")
        versions = prompt_versions(view["role"])
        require(versions == contract.constraints["prompt_versions"], "role changed")
        request_id = fingerprint(view, root, versions)
        require(request_id == contract.constraints["rsi_request"], "skill or snapshot changed")
        mode = contract.constraints["provider"]
        cfg = model_config(mode)
        cfg.time_budget_sec = 600
        out = local_path(root / "agents", Path(contract.output_ptr))
        decision = react(view, cfg, out.parent, provider, root=root, contract_id=contract.id)
        publish(out, dict(request_id=request_id, prompt_versions=versions, decision=decision))
        report = ReportResultTool(ledger=ledger).execute(
            summary="Decision saved", claim={"goal_met": True}, files_written=[str(out)]
        )
        require(not report.startswith("ERROR"), report)
    finally:
        finalize_worker_if_no_report(ledger)
