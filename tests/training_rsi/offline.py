"""Deterministic CPU fixtures for TrainingRSI. Never dispatch to a live backend."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from contextlib import closing
from itertools import combinations
from pathlib import Path
from statistics import mean

import yaml

if __name__ == "__main__":
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[2] / "flagscale_agent/skills/training-rsi/scripts")
    )

from training_rsi import design, layouts
from training_rsi.operations import Tools
from training_rsi.runner import BudgetExhausted
from training_rsi.state import State, digest, encode
from training_rsi.task import load_task, load_yaml, require


def patch_candidates(task, plan):
    for name, patch in task["search"].get("patches", {}).items():
        if plan["edits"].get("patch") == name:
            continue
        yield dict(
            name=name,
            type="compute",
            level=patch["level"],
            source=patch["module"],
            observation=patch["observation"],
            extra_gib=patch["extra_gib"],
            requires=patch["requires"],
            conflicts=patch["conflicts"],
            edits={"patch": name},
        )


def compose(items, width=2):
    for size in range(1, min(width, len(items)) + 1):
        for group in combinations(items, size):
            names = {o["name"] for o in group}
            if any(
                not set(o.get("requires", [])) <= names
                or names.intersection(o.get("conflicts", []))
                for o in group
            ):
                continue
            edits = {}
            for o in group:
                if any(k in edits and edits[k] != v for k, v in o["edits"].items()):
                    break
                edits.update(o["edits"])
            else:
                if edits:
                    yield group, edits


class OfflineReplay:
    def __init__(self, state):
        self.state = state
        self.task = state.task
        require(self.task["execution"]["type"] == "replay", "offline fixtures require replay")
        self.executor = Tools(state)
        self.search = self.task["search"]
        self.pair_cost = 2 * self.task["measurement"]["pairs"]
        self.seen = set()

    def drive(self):
        with self.state.writer():
            if self.state.get("refs", "outcome"):
                return self.state.status()
            self.executor.initialize()
            self.seen.clear()
            starts = self.screen()
            if not starts:
                return self.executor.finish(None, "blocked_no_baseline", "no valid replay layout")
            base = starts[0][0]
            self.state.put("refs", "baseline", base["plan_id"])
            try:
                if "screen" in self.task["measurement"]:
                    # Run the trusted entry again, even if a faster layout won.
                    rid = self.state.get("refs", "reference")
                    initial = self.state.get("experiments", rid)["plan_id"]
                    ref = self.executor.run(
                        self.executor.plan(initial), "reference", "formal-reference", reserve=1
                    )
                    if not ref["valid"]:
                        self.executor.note(
                            "failed-reference",
                            "invalid_reference",
                            run_id=ref["run_id"],
                            reason=ref["reason"],
                        )
                        return self.executor.finish(None, "blocked_reference", ref["reason"])
                    self.state.put("refs", "formal_reference", ref["run_id"])
                best = self.optimize(starts)
                if best != base:
                    proof = self.executor.series(base, best, "delivery")
                    if proof and proof["stable"]:
                        return self.executor.finish(
                            best, "stable_speedup", "paired replay confirmed"
                        )
                result = self.executor.run(base, "reproduce", "baseline_replay")
                if result["valid"]:
                    return self.executor.finish(base, "baseline_only", "verified replay control")
                return self.executor.finish(None, "blocked_reproduction", result["reason"])
            except BudgetExhausted as exc:
                return self.executor.finish(None, "blocked_budget", str(exc))

    def validate(self, child, pred, parent, base, best):
        controls = {p["plan_id"]: p for p in (parent, base, best)}
        reserve = self.pair_cost * (len(controls) + 1)
        smoke = self.executor.run(child, "smoke", "trial-smoke", reserve=reserve + 1)
        if not smoke["valid"]:
            self.executor.record_failure(child, pred, smoke)
            return None
        trial = self.executor.trial(child, pred, reserve=reserve)
        if not trial:
            return None
        for control in controls.values():
            proof = self.executor.series(control, child, "candidate", reserve=self.pair_cost)
            if not proof or not proof["stable"]:
                return None
        return trial

    def screen(self):
        plans = {}
        for i, raw in enumerate(self.search.get("layouts", [])):
            try:
                layout = layouts.check_layout(self.task, raw)
            except ValueError as error:
                self.executor.note(f"layout-{i}", "reject_layout", layout=raw, reason=str(error))
                continue
            plan = layouts.make_plan(self.task, layout)
            plans[plan["plan_id"]] = plan
        # Keep the trusted original first, independently of preference or hints.
        if not plans:
            return []
        first = next(iter(plans))
        good = []
        for pid in list(plans)[: self.search["max_layouts"]]:
            if pid != first and not self.state.get("refs", "reference"):
                # The second layout cannot become its own correctness oracle.
                break
            plan = plans[pid]
            self.executor.freeze(plan)
            self.seen.add(plan["config_id"])
            try:
                smoke = self.executor.run(plan, "smoke", "screen-smoke", reserve=2)
                if not smoke["valid"]:
                    continue
                kind = "screen_reference" if pid == first else "screen"
                result = self.executor.run(plan, kind, "initial", reserve=1)
            except BudgetExhausted:
                break
            if result["valid"]:
                if pid == first:
                    self.state.put("refs", "reference", result["run_id"])
                good.append((plan, result))
        good.sort(key=lambda x: x[1]["mean_ms"])
        if len(good) > 1:
            (a, x), (b, y) = good[:2]
            if y["mean_ms"] - x["mean_ms"] <= max(
                self.executor.measurement["min_delta_ms"],
                x["within_run_sd_ms"],
                y["within_run_sd_ms"],
            ):
                try:
                    tie = self.executor.series(a, b, "baseline_tie", reserve=1)
                    if tie and mean(tie["control_ms"]) > mean(tie["candidate_ms"]):
                        good[0], good[1] = good[1], good[0]
                except BudgetExhausted:
                    self.executor.note("tie", "unresolved_tie", reason="budget")
        return good

    def proposals(self, plan, measured, reserve):
        pid = plan["plan_id"]
        profile = self.executor.run(plan, "profile", "inspect", reserve=reserve)
        if not profile["valid"]:
            self.executor.note("trace-" + pid, "missing_evidence", reason=profile["reason"])
            return []
        try:
            trace = profile["trace"]
            request = trace.get("measurement_request")
            if request:
                # One bounded supplementary capture per starting point. Requests cannot
                # change the workload, command, devices or length of the training run.
                scope = design.capture_scope(self.task, request)
                self.executor.note(
                    "observe-" + pid,
                    "supplement",
                    reason=request["reason"],
                    capture=scope,
                    source=profile["run_id"],
                )
                detail = self.executor.run(
                    plan,
                    "profile",
                    "supplement",
                    reserve=reserve,
                    follow_up_of=profile["run_id"],
                    capture=scope,
                )
                if not detail["valid"]:
                    self.executor.note("trace-" + pid, "missing_evidence", reason=detail["reason"])
                    return []
                profile = detail
                # Do not mix event IDs or timestamps from separate launches.
                trace = detail["trace"]
            trace = dict(
                trace,
                opportunities=[
                    *trace.get("opportunities", []),
                    *patch_candidates(self.task, plan),
                ],
            )
            items = design.attribute(plan, dict(profile, trace=trace))
        except (KeyError, ValueError, TypeError) as e:
            self.executor.note("trace-" + pid, "missing_evidence", reason=str(e))
            return []
        for o in items:
            self.state.put("opportunities", o["opportunity_id"], o)
        if not items:
            self.executor.note(
                "trace-" + pid,
                "missing_evidence",
                run_id=profile["run_id"],
                reason="no supported opportunity",
                request=profile["trace"].get("request"),
            )
        proposals = []
        for group, edits in compose(items):
            ids = [o["opportunity_id"] for o in group]
            try:
                child = layouts.make_plan(self.task, plan["layout"], edits, plan, ids)
            except (ValueError, KeyError) as exc:
                self.executor.note(
                    "reject-" + digest(ids), "invalid_candidate", opportunities=ids, reason=str(exc)
                )
                continue
            if child["config_id"] in self.seen:
                continue
            try:
                pred = design.predict(self.task, measured, profile["trace"], group)
            except (KeyError, TypeError, ValueError) as e:
                pred = dict(memory="unknown", request=str(e))
            pred["priority"] = (
                pred.get("savings_ms", 0) - pred.get("replay_error_ms", 0)
            ) / self.search["estimate_s"]
            key = child["plan_id"]
            self.state.put(
                "predictions",
                key,
                dict(
                    pred,
                    plan_id=key,
                    revision=1,
                    parent=pid,
                    opportunities=ids,
                    profile=profile["run_id"],
                ),
            )
            if pred["memory"] != "fits":
                self.executor.note(
                    "queue-" + key,
                    "needs_evidence" if pred["memory"] == "unknown" else "over_capacity",
                    plan_id=key,
                    reason=pred,
                )
                continue
            self.seen.add(child["config_id"])
            self.executor.freeze(child)
            proposals.append((child, pred))
        return proposals

    def update_queue(self, order, queue, completed):
        """Widen the error band of related proposals, without attributing residuals to a kernel."""
        feedback = next(
            (
                row
                for row in reversed(self.state.rows("feedback"))
                if row["plan_id"] == completed["plan_id"]
            ),
            None,
        )
        if not feedback or feedback["residual_ms"] is None:
            return
        changed = False
        for pid in order:
            plan, pred = queue[pid]
            if not set(plan["opportunities"]).intersection(completed["opportunities"]):
                continue
            if pred["predicted_ms"] is None:
                continue
            error = abs(feedback["residual_ms"])
            if error <= pred["replay_error_ms"]:
                continue
            revision = pred.get("revision", 1) + 1
            updated = dict(
                pred,
                revision=revision,
                replay_error_ms=error,
                priority=(pred["savings_ms"] - error) / self.search["estimate_s"],
            )
            self.state.put(
                "predictions",
                f"{pid}-{revision}",
                dict(
                    updated,
                    plan_id=pid,
                    evidence_run=feedback["run_id"],
                    previous_revision=revision - 1,
                ),
            )
            queue[pid] = (plan, updated)
            changed = True
        if changed:
            order.sort(key=lambda key: -queue[key][1]["priority"])
            self.executor.note(
                "reorder-" + completed["plan_id"],
                "reorder",
                order=order.copy(),
                source=feedback["run_id"],
            )

    def optimize(self, starts):
        base = best = starts[0][0]
        candidates = 0
        for _ in range(self.search["max_depth"]):
            if not starts or candidates >= self.search["max_candidates"]:
                break
            branches = {p["plan_id"]: (p, m) for p, m in starts}
            queue = {}
            for pid in branches:
                try:
                    # Once a runnable candidate exists, don't spend its validation
                    # reserve on another branch's profile.
                    reserve = (
                        2 * self.pair_cost + 2 if queue else (self.pair_cost if best != base else 1)
                    )
                    for p, pred in self.proposals(*branches[pid], reserve=reserve):
                        queue[p["plan_id"]] = (p, pred)
                except BudgetExhausted:
                    break
            starts = []
            order = sorted(queue, key=lambda pid: -queue[pid][1]["priority"])
            while order and candidates < self.search["max_candidates"]:
                pid = order.pop(0)
                child, pred = queue[pid]
                parent = branches[child["parent_plan_id"]][0]
                try:
                    trial = self.validate(child, pred, parent, base, best)
                except BudgetExhausted:
                    self.executor.note(
                        "budget-" + pid,
                        "deferred",
                        plan_id=pid,
                        reason="reserve final verification",
                    )
                    continue
                candidates += 1
                self.update_queue(order, queue, child)
                if trial:
                    best = child
                    starts.append((child, trial))
                    target = self.search.get("target_ms")
                    if target and trial["mean_ms"] <= target:
                        return best
        return best


def main(argv=None):
    parser = argparse.ArgumentParser(description="Start or resume a replay-only test fixture")
    parser.add_argument("task", type=Path)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        # Reject a live task before resolving any launcher or container-specific files.
        execution = load_yaml(args.task).get("execution", {}).get("type")
        require(execution == "replay", "offline fixtures require replay")
        task = load_task(args.task)
        require(task["execution"]["type"] == "replay", "offline fixtures require replay")
        resume = (args.root / "state.sqlite").exists()
        with closing(State(args.root, None if resume else task)) as state:
            require(digest(state.task) == digest(task), "different replay fixture at this root")
            if resume:
                require(
                    state.get("refs", "offline_fixture") == digest(task), "not an offline fixture"
                )
            else:
                state.put("refs", "offline_fixture", digest(task))
            result = OfflineReplay(state).drive()
    except (
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        sqlite3.Error,
        yaml.YAMLError,
    ) as exc:
        print(f"offline replay: {exc}", file=sys.stderr)
        return 2
    print(encode(result))
    return int(result["outcome"].startswith("blocked"))


if __name__ == "__main__":
    raise SystemExit(main())
