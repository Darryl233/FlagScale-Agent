"""Durable experiment orders. Only the main session submits measurements.

Live execution runs in an independent process so a lost agent session does not
orphan a running measurement or make resume resubmit an ambiguous order.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from .environment import check_protocol, execution_adapter
from .state import Conflict, digest, publish, read
from .task import number, require
from .verify import measurement_for, validate_run


class Pending(RuntimeError):
    pass


class BudgetExhausted(RuntimeError):
    pass


def supervise(work):
    job = read(work / "job.json")
    require(check_protocol(job["task"]).supervised, "not a supervised job")
    driver = execution_adapter(job["task"])
    t0 = time.monotonic()
    try:
        raw = driver.run(job["task"], job["plan"], job["order"], work)
    except Exception as e:
        raw = {"status": "failed", "reason": f"{type(e).__name__}: {e}"}
    raw["device_seconds"] = driver.device_seconds(
        work, time.monotonic() - t0, job["task"]["cluster"]["world_size"]
    )
    publish(work / "receipt.json", raw)


class ExperimentWorker:
    def __init__(self, state):
        self.state = state
        self.task = state.task
        self.execution = check_protocol(self.task)
        self.driver = execution_adapter(self.task)

    def affordable(self, n):
        status = self.state.status()
        budget = self.task.get("budget", {})
        estimate = n * self.task["search"]["estimate_s"]
        remaining = budget.get("device_hours", float("inf")) - status["device_hours"]
        wall = budget.get("wall_minutes", float("inf")) * 60
        used = time.time() - self.state.get("refs", "start")
        return (
            remaining * 3600 >= estimate * self.task["cluster"]["world_size"]
            and used + estimate <= wall
            and status["runs"] + n <= budget.get("max_runs", float("inf"))
        )

    def execute(self, plan, kind, key, reference=None, reserve=0, **fields):
        state = self.state
        rid = "r-" + digest([self.task["task_id"], plan["plan_id"], kind, key])[:20]
        done = state.get("experiments", rid)
        if done:
            if digest(read(state.root / "runs" / rid / "receipt.json")) != done["receipt_digest"]:
                raise Conflict(f"receipt changed for {rid}")
            return done
        work = state.root / "runs" / rid
        order = state.get("orders", rid)
        if not order:
            if state.status()["pending"]:
                raise Pending("unresolved previous run, resume it before launching another")
            if not self.affordable(1 + reserve):
                raise BudgetExhausted(f"insufficient budget for {kind} and {reserve} reserved runs")
            order = dict(
                schema_version=1,
                task_id=self.task["task_id"],
                run_id=rid,
                order_id="e-" + rid,
                plan_id=plan["plan_id"],
                kind=kind,
                purpose=key,
                timeout_s=self.task["search"]["timeout_s"],
                reference=reference,
                **fields,
            )
            if self.execution.pinned:
                order["devices"] = state.get("facts", "cluster")["devices"]
                order["measurement"] = measurement_for(self.task, order)
                order["experiment_id"] = state.get("refs", "experiment_id")
            if kind == "profile" and "capture" not in order:
                window = measurement_for(self.task, kind)
                order["capture"] = dict(
                    global_ranks=self.task["search"]["profile_ranks"],
                    skip_steps=window["warmup_updates"],
                    steps=min(2, window["timed_updates"]),
                )
            state.commit(
                [
                    ("orders", rid, order),
                    (
                        "decisions",
                        rid,
                        dict(
                            action=kind,
                            reason=key,
                            run_id=rid,
                            plan_id=plan["plan_id"],
                            reserved_runs=reserve,
                        ),
                    ),
                ]
            )
        require(order["reference"] == reference, "reference changed during recovery")
        work.mkdir(parents=True, exist_ok=True)
        publish(state.root / "orders" / order["order_id"] / "order.json", order)
        receipt = work / "receipt.json"
        if not receipt.exists():
            if self.execution.supervised:
                self.launch(work, order, plan)
            else:
                self.driver.execute(self.task, plan, order, work)
        if self.execution.pinned:
            # Retry release if the submitting process disconnected after the terminal receipt.
            self.driver.release_completed(work, order)
        return self.record(order, plan, read(receipt))

    def launch(self, work, order, plan):
        marker = work / "submitted"
        if marker.exists():
            raise Pending(
                f"{work.name} already submitted. Check {work}/supervisor.log and resume after collection"
            )
        publish(work / "job.json", dict(task=self.task, order=order, plan=plan))
        # The exclusive marker spans the spawn/receipt gap, even after a crash.
        with marker.open("x"):
            pass
        with (work / "supervisor.log").open("w") as log:
            p = subprocess.Popen(
                [sys.executable, Path(__file__).parents[1] / "supervise.py", str(work)],
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
            )
            publish(work / "handle.json", dict(pid=p.pid, started=time.time()))
            p.wait()
        if not (work / "receipt.json").exists():
            raise Pending(f"no terminal receipt for {work.name}, refusing to relaunch")

    def record(self, order, plan, raw):
        rid = order["run_id"]
        existing = self.state.get("experiments", rid)
        if existing and digest(raw) != existing["receipt_digest"]:
            raise Conflict(f"receipt changed for {rid}")
        reference = None
        if order["reference"]:
            ref_id = order["reference"]
            reference = self.state.get("references", ref_id)
            if not reference:
                ref = self.state.get("experiments", ref_id)
                reference = read(self.state.root / "runs" / ref_id / "receipt.json")
                if not ref["valid"] or digest(reference) != ref["receipt_digest"]:
                    raise Conflict("invalid reference")
        result = dict(
            order,
            receipt_digest=digest(raw),
            device_seconds=number(raw["device_seconds"], "device_seconds"),
        )
        if raw.get("errors"):
            result["diagnostics"] = raw["errors"][:4]
        try:
            result.update(validate_run(self.task, plan, order, raw, reference), valid=True)
        except (ValueError, KeyError, IndexError, TypeError) as e:
            result.update(valid=False, reason=str(e))
        publish(self.state.root / "orders" / order["order_id"] / "out/result.json", result)
        return self.state.put("experiments", rid, result)
