"""Dispatch read-only decisions using the skill's methodology and operating guide."""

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
ROLES = {
    "screen": "coordinator",
    "attribute": "coordinator",
    "diagnose": "attribution",
    "design": "design",
    "experiment": "experiment",
}


def messages(view):
    """Only vetted methodology goes into system. Keep task data in the user message."""
    phase = view["role"]
    require(phase in ROLES, "unknown TrainingRSI decision phase")
    prompts = SKILL / "system_prompts"
    system = "\n\n".join(
        (prompts / f"{name}.md").read_text(encoding="utf-8").strip()
        for name in ("common", ROLES[phase])
    )
    guide = (SKILL / "references/decisions.md").read_text(encoding="utf-8")
    intro, *sections = guide.split("\n## ")
    guides = dict(section.split("\n", 1) for section in sections)
    require(guides.keys() == ROLES.keys(), "incomplete skill decision guide")
    request = f"{intro}\n## {phase}\n{guides[phase]}\n本轮只读快照\n{encode(view)}"
    return [{"role": "system", "content": system}, {"role": "user", "content": request}]


def validate_decision(view, decision):
    require(isinstance(decision, dict), "expected a decision object")
    order = decision.get("order")
    reason = decision.get("reason")
    require(
        isinstance(order, list)
        and all(isinstance(k, str) for k in order)
        and sorted(order) == sorted(view["options"])
        and isinstance(reason, str)
        and reason.strip(),
        "invalid agent selection",
    )
    proposal = decision.get("proposal")
    if proposal is not None:
        require(
            view["role"] == "diagnose"
            and isinstance(proposal, dict)
            and set(proposal) == {"switch", "event_id"}
            and proposal["switch"] in view.get("allowed_switches", [])
            and isinstance(proposal["event_id"], str)
            and proposal["event_id"] in view.get("evidence", {}),
            "unobserved event or unsupported switch",
        )


class AgentPolicy:
    def __init__(self, root, provider):
        self.root = root
        self.provider = provider

    def __call__(self, view):
        from flagscale_agent.react.multi_agent.dispatch import poll_dispatch, start_dispatch_many
        from flagscale_agent.react.multi_agent.ledger import TaskLedger
        from flagscale_agent.react.multi_agent.spawn import SpawnWorkerTool

        # A revised role prompt or guide must not reuse an earlier model response.
        request_id = digest(messages(view))
        directory = self.root / "agents" / digest([self.provider, request_id])
        ledger = TaskLedger(str(self.root / "ledger"))
        ctx = directory / "context.json"
        out = directory / "out/result.json"
        handle = directory / "dispatch.json"
        spawn = SpawnWorkerTool(
            agent_bin=str(WORKER), ledger=ledger, session_dir=str(self.root / "agents")
        )
        if handle.exists():
            job = read(handle)
        else:
            publish(ctx, view)
            out.parent.mkdir(exist_ok=True)
            spec = dict(
                goal=f"TrainingRSI {view['role']} decision",
                constraints=dict(
                    rsi_role=view["role"],
                    rsi_request=request_id,
                    provider=self.provider,
                    writable=[str(out.parent)],
                ),
                inputs=[dict(kind="path", value=str(ctx))],
                output_ptr=str(out),
                deadline_minutes=10,
                _env={"PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]},
                acceptance=[
                    dict(
                        kind="check_command",
                        check=shlex.join([sys.executable, "-m", "json.tool", str(out)]),
                        cwd=str(directory),
                    )
                ],
            )
            job = start_dispatch_many([spec], degree=1, spawn=spawn, ledger=ledger)
            publish(handle, job)
        deadline = time.monotonic() + 620
        while True:
            res = poll_dispatch(job["dispatch_id"], ledger=ledger)
            if res["state"] == "complete":
                break
            require(
                res["state"] == "running" and time.monotonic() < deadline,
                f"agent did not complete: {handle}",
            )
            time.sleep(1)
        require(res["records"][0]["passed"], f"worker result rejected: {res['records']}")
        decision = read(out)
        require(decision["request_id"] == request_id, "worker returned stale decision")
        validate_decision(view, decision)
        return dict(
            decision,
            dispatch_id=job["dispatch_id"],
            contract_id=res["records"][0]["task_id"],
        )


def worker_main(provider=None):
    """One bounded model decision. Only the parent submits training jobs."""
    from flagscale_agent.react.config import AgentConfig
    from flagscale_agent.react.multi_agent.ledger import TaskLedger
    from flagscale_agent.react.multi_agent.report_result import ReportResultTool
    from flagscale_agent.react.multi_agent.wiring import finalize_worker_if_no_report
    from flagscale_agent.react.providers import get_provider

    ledger = TaskLedger(os.environ["FLAGSCALE_TASKS_DIR"])
    try:
        contract = ledger.get(os.environ["FLAGSCALE_TASK_ID"]).contract
        view = read(contract.inputs[0]["value"])
        request = messages(view)
        request_id = digest(request)
        require(request_id == contract.constraints["rsi_request"], "skill or snapshot changed")
        if provider is None:
            cfg = AgentConfig.auto_load(provider=contract.constraints["provider"])
            provider = get_provider(
                cfg.provider,
                cfg.model,
                cfg.api_key,
                cfg.base_url,
                cfg.max_output_tokens,
                thinking_budget=cfg.thinking_budget,
                temperature=cfg.temperature,
            )
        response = provider.chat(request, tools=[])
        decision = json.loads(response["content"] or "")
        validate_decision(view, decision)
        result = dict(
            order=decision["order"],
            reason=decision["reason"],
            proposal=decision.get("proposal"),
            request_id=request_id,
        )
        publish(Path(contract.output_ptr), result)
        report = ReportResultTool(ledger=ledger).execute(
            summary="Decision saved", claim={"goal_met": True}, files_written=[contract.output_ptr]
        )
        require(not report.startswith("ERROR"), report)
    finally:
        finalize_worker_if_no_report(ledger)
