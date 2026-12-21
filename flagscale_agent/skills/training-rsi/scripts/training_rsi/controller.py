"""Single-writer executor for validated TrainingRSI operations."""

from __future__ import annotations

import time

import yaml

from .runner import BudgetExhausted, ExperimentWorker
from .state import digest, publish
from .task import require
from .verify import compare


class Controller:
    def __init__(self, state, *, reader=None, policy=None, mode=None):
        self.state = state
        self.task = state.task
        self.worker = ExperimentWorker(state)
        self.search = self.task["search"]
        self.measurement = self.task["measurement"]
        self.reader = reader
        self.policy = policy
        self.mode = mode
        self.reference = None
        self.pair_cost = 2 * self.measurement["pairs"]

    def note(self, key, action, **data):
        return self.state.put("decisions", key, dict(action=action, **data))

    def freeze(self, plan):
        pid = plan["plan_id"]
        path = self.state.root / "plans" / pid
        self.state.put("plans", pid, plan)
        publish(path / "manifest.json", plan)
        if "patch" in plan["edits"]:
            publish(path / "changes.patch", self.search["patches"][plan["edits"]["patch"]]["diff"])
        publish(path / "train.yaml", yaml.safe_dump(plan["config"], sort_keys=False))
        return pid

    def run(self, plan, kind, key, **kw):
        return self.worker.execute(plan, kind, key, self.reference, **kw)

    def series(self, control, candidate, label, reserve=0):
        series_id = "s-" + digest([control["plan_id"], candidate["plan_id"], label])[:16]
        pairs = []
        for i in range(self.measurement["pairs"]):
            pair = {}
            for arm in "AB" if i % 2 == 0 else "BA":
                plan = control if arm == "A" else candidate
                row = self.run(
                    plan,
                    "retest",
                    f"{label}/{series_id}/{i}/{arm}",
                    series_id=series_id,
                    pair_index=i,
                    arm=arm,
                    reserve=reserve,
                )
                if not row["valid"]:
                    self.note(
                        series_id, "invalid_comparison", run_id=row["run_id"], reason=row["reason"]
                    )
                    return None
                pair[arm] = row
            pairs.append((pair["A"], pair["B"]))
        result = compare(pairs, self.measurement)
        return self.state.put(
            "comparisons", series_id, dict(result, series_id=series_id, purpose=label)
        )

    def trial(self, child, pred, reserve, label="trial"):
        pid = child["plan_id"]
        smoke = self.run(child, "smoke", f"{label}-smoke", reserve=1 + reserve)
        if not smoke["valid"]:
            self.note(f"{label}-{pid}", "invalid", run_id=smoke["run_id"], reason=smoke["reason"])
            return None
        trial = self.run(child, "trial", label, reserve=reserve)
        if not trial["valid"]:
            self.note(f"{label}-{pid}", "invalid", run_id=trial["run_id"], reason=trial["reason"])
            return None
        self.state.put(
            "feedback",
            trial["run_id"] if self.policy else pid,
            dict(
                plan_id=pid,
                run_id=trial["run_id"],
                residual_ms=None
                if pred["predicted_ms"] is None
                else trial["mean_ms"] - pred["predicted_ms"],
                peak_delta_gib=[x - y for x, y in zip(trial["peak_gib"], pred["peak_gib"])],
            ),
        )
        return trial

    def confirm(self, child, controls, base, best, label="candidate"):
        pid = child["plan_id"]
        comparisons = {}
        for control_id, control in controls.items():
            result = self.series(control, child, label, reserve=self.pair_cost)
            if not result:
                return None
            comparisons[control_id] = result
        wins = all(comparisons[p["plan_id"]]["stable"] for p in (base, best))
        self.note(
            "verify-" + pid + label,
            "verified" if wins else "inconclusive",
            plan_id=pid,
            comparisons=[r["series_id"] for r in comparisons.values()],
        )
        return wins

    def finish(self, plan, outcome):
        pid = plan["plan_id"] if plan else None
        self.state.commit(
            [
                ("refs", "best", pid),
                ("refs", "outcome", outcome),
                ("refs", "end", time.time()),
                ("decisions", "finish", {"action": "finish", "plan_id": pid, "reason": outcome}),
            ]
        )
        return self.state.status()

    def drive(self):
        with self.state.writer():
            if self.state.get("refs", "outcome"):
                return self.state.status()
            independent = self.state.get("refs", "independent")
            if independent:
                self.reference = self.state.get("refs", "reference")
                plan = self.state.get("plans", independent)
                result = self.run(plan, "reproduce", "independent")
                return self.finish(
                    plan if result["valid"] else None,
                    "reproduced" if result["valid"] else "blocked_reproduction",
                )
            mode = self.mode or self.state.get("refs", "mode") or "configured"
            if mode == "offline":
                require(not self.worker.live and not self.policy, "--offline requires replay data")
            self.state.put("refs", "mode", mode)
            if mode != "offline" and self.policy is None:
                from .agent import AgentPolicy

                self.policy = AgentPolicy(self.state.root, mode)
            if self.worker.live:
                from .adapters.ascend_pair import discover

                facts = discover(self.task)
            else:
                facts = self.task["cluster"]
            self.state.put("facts", "cluster", facts)
            publish(self.state.root / "facts/cluster.json", facts)
            if not self.state.get("refs", "start"):
                self.state.put("refs", "start", time.time())
            if mode == "offline":
                from .offline import OfflineReplay

                return OfflineReplay(self).drive()
            from .search import AgentSearch

            return AgentSearch(self).drive()

    def deliver(self, base, best):
        try:
            if best != base:
                proof = self.series(base, best, "delivery")
                if proof and proof["stable"]:
                    return self.finish(best, "stable_speedup")
            check = self.run(base, "reproduce", "baseline_replay")
            if check["valid"]:
                return self.finish(base, "baseline_only")
        except BudgetExhausted:
            return self.finish(None, "blocked_budget")
        return self.finish(None, "blocked_reproduction")
