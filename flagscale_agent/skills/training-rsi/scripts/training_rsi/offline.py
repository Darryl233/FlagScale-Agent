"""Deterministic regression fixture. Never used to select actions on hardware."""

from statistics import mean

from . import design, layouts, patches
from .runner import BudgetExhausted
from .state import digest


class OfflineReplay:
    def __init__(self, executor):
        self.executor = executor
        self.state = executor.state
        self.task = executor.task
        self.search = executor.search
        self.seen = set()

    def drive(self):
        starts = self.screen()
        if not starts:
            return self.executor.finish(None, "blocked_no_baseline")
        base = starts[0][0]
        self.state.put("refs", "baseline", base["plan_id"])
        return self.executor.deliver(base, self.optimize(starts))

    def validate(self, child, pred, parent, base, best):
        controls = {p["plan_id"]: p for p in (parent, base, best)}
        trial = self.executor.trial(child, pred, self.executor.pair_cost * (len(controls) + 1))
        if trial and self.executor.confirm(child, controls, base, best):
            return trial
        return None

    def screen(self):
        plans = {}
        for i, raw in enumerate(layouts.initial_layouts(self.task)):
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
        order = list(plans)[1:]
        good = []
        for pid in [first, *order][: self.search["max_layouts"]]:
            plan = plans[pid]
            self.executor.freeze(plan)
            self.seen.add(plan["config_id"])
            try:
                smoke = self.executor.run(plan, "smoke", "screen-smoke", reserve=2)
                if not smoke["valid"]:
                    continue
                if self.executor.reference is None and pid != first:
                    # A second layout must not become its own correctness oracle.
                    break
                result = self.executor.run(plan, "screen", "initial", reserve=1)
            except BudgetExhausted:
                break
            if result["valid"]:
                if not self.executor.reference:
                    self.executor.reference = self.state.put("refs", "reference", result["run_id"])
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
                    *patches.candidates(self.task, plan),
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
        for group, edits in design.compose(items):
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
        feedback = self.state.get("feedback", completed["plan_id"])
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
            order = list(branches)
            queue = {}
            for pid in order:
                try:
                    # Once a runnable candidate exists, don't spend its validation
                    # reserve on another branch's profile.
                    reserve = (
                        2 * self.executor.pair_cost + 2
                        if queue
                        else (self.executor.pair_cost if best != base else 1)
                    )
                    for p, pred in self.proposals(*branches[pid], reserve=reserve):
                        queue[p["plan_id"]] = (p, pred)
                except BudgetExhausted:
                    break
            ranked = sorted(queue, key=lambda pid: -queue[pid][1]["priority"])
            starts = []
            order = ranked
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
