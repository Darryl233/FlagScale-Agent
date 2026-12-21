"""Single-writer executor for validated TrainingRSI operations."""

from __future__ import annotations

import time
import uuid
from statistics import mean

import yaml

from .runner import BudgetExhausted, ExperimentWorker
from .state import digest, publish
from .task import require
from .verify import compare, related_predictions


class ReferenceUnavailable(RuntimeError):
    """A failed trusted run blocks all comparisons, irrespective of the candidate."""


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
        reference = self.reference
        if "screen" in self.measurement:
            if kind == "screen_reference":
                reference = None
            elif kind == "reproduce" or (
                kind == "retest" and key.partition("/")[0] != "baseline_tie"
            ):
                reference = self.formal_reference(reserve=1 + kw.get("reserve", 0))
        return self.worker.execute(plan, kind, key, reference, **kw)

    def formal_reference(self, reserve=0):
        """A short numerical trace cannot substitute for a full reference."""
        rid = self.state.get("refs", "formal_reference")
        if rid:
            return rid
        if self.state.get("refs", "independent"):
            return self.reference
        ref = self.state.get("experiments", self.reference)
        if not ref or not ref["valid"]:
            raise ReferenceUnavailable("missing trusted short reference")
        plan = self.state.get("plans", ref["plan_id"])
        row = self.run(plan, "reference", "formal-reference", reserve=reserve)
        if not row["valid"]:
            self.note(
                "failed-reference", "invalid_reference", run_id=row["run_id"], reason=row["reason"]
            )
            raise ReferenceUnavailable(row["reason"])
        return self.state.put("refs", "formal_reference", row["run_id"])

    def h100_facts(self):
        from .adapters import h100_pool, h100_ssh

        h100_pool.validate_cluster(self.task["cluster"])
        if not self.state.get("refs", "experiment_id"):
            self.state.put("refs", "experiment_id", uuid.uuid4().hex)
        # On recovery a busy group may be our own already submitted job.
        facts = self.state.get("facts", "cluster")
        wait = self.search.get("allocation_wait_s", 0)
        if "wall_minutes" in self.task.get("budget", {}):
            wait = min(wait, self.task["budget"]["wall_minutes"] * 60)
        deadline = time.monotonic() + wait
        delay = 5
        while not facts:
            try:
                facts = h100_ssh.discover(self.task, self.state.root)
            except h100_pool.GroupUnavailable:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(delay, remaining))
                delay = min(30, delay * 2)
        self.state.put("facts", "cluster", facts)
        publish(self.state.root / "facts/cluster.json", facts)
        return facts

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

    def _review(self, child, pred, kind, reason, **details):
        """Record the hypotheses affected at observation time, even across a resume."""
        key = details.get("run_id") or details["series_id"]
        if self.state.get("reviews", key):
            return
        related = related_predictions(
            child, self.state.rows("predictions"), self.state.rows("opportunities")
        )
        self.state.put(
            "reviews",
            key,
            dict(
                plan_id=child["plan_id"],
                kind=kind,
                reason=reason,
                revision=pred.get("revision"),
                related=related,
                **details,
            ),
        )

    def trial(self, child, pred, reserve, label="trial"):
        pid = child["plan_id"]
        for kind, key, cost in (
            ("smoke", f"{label}-smoke", reserve + 1),
            ("trial", label, reserve),
        ):
            trial = self.run(child, kind, key, reserve=cost)
            if not trial["valid"]:
                reason = str(trial["reason"])
                self.note(f"{label}-{pid}", "invalid", run_id=trial["run_id"], reason=reason)
                if reason.lower().startswith("oom") or "out of memory" in reason.lower():
                    self._review(
                        child, pred, kind, "capacity", run_id=trial["run_id"], failure=reason
                    )
                return None
        expected = pred["predicted_ms"]
        residual = None if expected is None else trial["mean_ms"] - expected
        peak_delta = [x - y for x, y in zip(trial["peak_gib"], pred["peak_gib"])]
        feedback = dict(
            plan_id=pid,
            run_id=trial["run_id"],
            residual_ms=residual,
            peak_delta_gib=peak_delta,
            predicted_ms=expected,
            measured_ms=trial["mean_ms"],
        )
        self.state.put("feedback", trial["run_id"] if self.policy else pid, feedback)
        tolerance = max(
            self.measurement["min_delta_ms"],
            trial["within_run_sd_ms"],
            pred.get("estimate", {}).get("uncertainty_ms", pred.get("replay_error_ms", 0)),
        )
        exceeded = [i for i, delta in enumerate(peak_delta) if delta > 0]
        if exceeded or (residual is not None and abs(residual) > tolerance):
            self._review(
                child,
                pred,
                "trial",
                "prediction",
                run_id=trial["run_id"],
                residual_ms=residual,
                tolerance_ms=tolerance,
                ranks_above_estimate=exceeded,
            )
        return trial

    def confirm(self, child, controls, base, best, label="candidate"):
        pid = child["plan_id"]
        comparisons = {}
        reserve = self.pair_cost + int(self.worker.backend == "h100_ssh")
        for control_id, control in controls.items():
            result = self.series(control, child, label, reserve=reserve)
            if not result:
                return None
            comparisons[control_id] = result
        # Only the paired parent comparison isolates the predicted change.
        parent = comparisons.get(child["parent_plan_id"])
        pred = self.state.get("predictions", pid)
        if parent and pred and pred.get("savings_ms") is not None:
            measured = mean(parent["savings_ms"])
            tolerance = max(
                parent["noise_ms"],
                pred.get("estimate", {}).get("uncertainty_ms", pred.get("replay_error_ms", 0)),
            )
            if abs(pred["savings_ms"] - measured) > tolerance:
                self._review(
                    child,
                    pred,
                    "retest",
                    "parent_savings",
                    series_id=parent["series_id"],
                    predicted_savings_ms=pred["savings_ms"],
                    measured_savings_ms=measured,
                    tolerance_ms=tolerance,
                )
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
            h100 = self.worker.backend == "h100_ssh"
            if h100:
                require(self.mode != "offline", "--offline requires replay data")
                if not self.state.get("refs", "independent"):
                    self.state.put(
                        "refs", "mode", self.mode or self.state.get("refs", "mode") or "configured"
                    )
                self.h100_facts()
            independent = self.state.get("refs", "independent")
            if independent:
                self.reference = self.state.get("refs", "reference")
                if h100:
                    ref = self.state.get("references", self.reference)
                    facts = self.state.get("facts", "cluster")
                    if not ref or len(ref.get("updates", [])) != (
                        self.measurement["warmup_updates"] + self.measurement["timed_updates"]
                    ):
                        return self.finish(None, "blocked_reference")
                    if (
                        ref["devices"] != facts["devices"]
                        or ref["entry_id"] != facts["inventory"]["entry"]
                    ):
                        self.note("independent", "reproduction_identity_mismatch")
                        return self.finish(None, "blocked_reproduction")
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
            if h100:
                facts = self.state.get("facts", "cluster")
            elif self.worker.live:
                from .adapters.ascend_pair import discover

                facts = discover(self.task)
            else:
                facts = self.task["cluster"]
            self.state.put("facts", "cluster", facts)
            publish(self.state.root / "facts/cluster.json", facts)
            if not self.state.get("refs", "start"):
                self.state.put("refs", "start", time.time())
            try:
                if mode == "offline":
                    from .offline import OfflineReplay

                    return OfflineReplay(self).drive()
                from .search import AgentSearch

                return AgentSearch(self).drive()
            except ReferenceUnavailable:
                return self.finish(None, "blocked_reference")

    def deliver(self, base, best):
        try:
            if best != base:
                independent = self.worker.backend == "h100_ssh"
                proof = self.series(base, best, "delivery", reserve=int(independent))
                if proof and proof["stable"]:
                    if not independent:
                        return self.finish(best, "stable_speedup")
                    check = self.run(best, "reproduce", "winner_replay")
                    if check["valid"]:
                        return self.finish(best, "stable_speedup")
                    self.note(
                        "winner_replay",
                        "invalid_reproduction",
                        run_id=check["run_id"],
                        reason=check["reason"],
                    )
            check = self.run(base, "reproduce", "baseline_replay")
            if check["valid"]:
                return self.finish(base, "baseline_only")
        except ReferenceUnavailable:
            return self.finish(None, "blocked_reference")
        except BudgetExhausted:
            return self.finish(None, "blocked_budget")
        return self.finish(None, "blocked_reproduction")
