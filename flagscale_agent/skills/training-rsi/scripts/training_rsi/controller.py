"""Rebuild decisions from immutable inputs and results, also on resume."""

from __future__ import annotations

import time
from statistics import mean

import yaml

from . import design, hints, layouts, patches
from .agent import validate_decision
from .runner import BudgetExhausted, ExperimentWorker
from .state import digest, publish
from .task import require
from .verify import compare


class Controller:
    def __init__(self, state, *, reader=None, policy=None):
        self.state = state
        self.task = state.task
        self.worker = ExperimentWorker(state)
        self.search = self.task["search"]
        self.measurement = self.task["measurement"]
        self.reader = reader
        self.policy = policy
        self.seen = set()
        self.reference = None
        self.pair_cost = 2 * self.measurement["pairs"]
        self.review_batch = {}

    def note(self, key, action, **data):
        return self.state.put("decisions", key, dict(action=action, **data))

    def choose(self, key, role, options, **context):
        """Persist an agent decision before executing it, so a restart can replay it."""
        saved = self.state.get("choices", key)
        if saved:
            require(set(saved["order"]) == set(options), "incompatible decision replay")
            return saved["order"]
        knowledge = hints.lookup(self.reader, self.task, role, **context)
        view = dict(
            role=role,
            options=options,
            knowledge=knowledge,
            constraints=dict(
                world_size=self.task["cluster"]["world_size"],
                capacity_gib=self.task["cluster"]["capacity_gib"],
                global_batch_size=self.task["update"]["global_batch_size"],
                precision=self.task["model"]["precision"],
            ),
            **context,
        )
        decision = {"order": list(options), "reason": "default evidence ranking"}
        if self.policy and (options or context.get("evidence")):
            # Pass only optimization inputs, never the launcher environment, dataset,
            # checkpoint, complete training template or original source files.
            model = {
                **self.task.get("template", {}).get("train", {}).get("model", {}),
                **self.task["model"],
            }
            status = self.state.status()
            view.update(
                model={
                    k: model[k]
                    for k in (
                        "num_layers",
                        "seq_length",
                        "hidden_size",
                        "num_attention_heads",
                        "num_experts",
                    )
                    if k in model
                },
                backend=status["backend"],
                topology=self.task["cluster"].get("topology"),
                baseline=status["baseline"],
                measurement_rules=self.measurement,
                budget=self.task.get("budget", {}),
                used=dict(runs=status["runs"], device_hours=status["device_hours"]),
                margin_gib=self.search["margin_gib"],
                estimate_s=self.search["estimate_s"],
            )
            decision = self.policy(view)
        validate_decision(view, decision)
        order = decision["order"]
        self.state.put("choices", key, dict(**view, **decision))
        return order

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
        result = self.worker.execute(plan, kind, key, self.reference, **kw)
        if self.policy:
            # Exclude raw profiles. Batch by search round, including replayed runs on resume.
            self.review_batch[result["run_id"]] = {
                k: result[k]
                for k in (
                    "plan_id",
                    "kind",
                    "purpose",
                    "valid",
                    "reason",
                    "errors",
                    "capture",
                    "mean_ms",
                    "within_run_sd_ms",
                    "peak_gib",
                    "device_seconds",
                    "series_id",
                    "pair_index",
                    "arm",
                )
                if k in result
            }
        return result

    def review_experiments(self, key):
        """Advisory evidence review. Numerical and speedup verdicts remain in verify.py."""
        if not self.review_batch:
            return None
        series = sorted({r["series_id"] for r in self.review_batch.values() if "series_id" in r})
        batch = self.review_batch
        self.review_batch = {}
        if self.state.get("decisions", key):
            return None
        try:
            self.choose(
                key,
                "experiment",
                batch,
                comparisons=[self.state.get("comparisons", sid) for sid in series],
                numerics=self.task["numerics"]["checks"],
                reference=self.reference,
            )
        except (OSError, ValueError) as error:
            # A missing commentary must not suppress a completed experiment or its verdict.
            self.note(key, "review_unavailable", run_ids=list(batch), reason=str(error))
            return None
        return self.state.get("choices", key)["reason"]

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

    def screen(self):
        plans = {}
        for i, raw in enumerate(layouts.initial_layouts(self.task)):
            try:
                layout = layouts.check_layout(self.task, raw)
            except ValueError as error:
                self.note(f"layout-{i}", "reject_layout", layout=raw, reason=str(error))
                continue
            plan = layouts.make_plan(self.task, layout)
            plans[plan["plan_id"]] = plan
        # Keep the trusted original first, independently of preference or hints.
        if not plans:
            return []
        first = next(iter(plans))
        order = self.choose(
            "layouts",
            "screen",
            {pid: p["layout"] for pid, p in plans.items() if pid != first},
            trusted_layout=plans[first]["layout"],
            max_layouts=self.search["max_layouts"],
        )
        good = []
        for pid in [first, *order][: self.search["max_layouts"]]:
            plan = plans[pid]
            self.freeze(plan)
            self.seen.add(plan["config_id"])
            try:
                smoke = self.run(plan, "smoke", "screen-smoke", reserve=2)
                if not smoke["valid"]:
                    continue
                if self.reference is None and pid != first:
                    # A second layout must not become its own correctness oracle.
                    break
                result = self.run(plan, "screen", "initial", reserve=1)
            except BudgetExhausted:
                break
            if result["valid"]:
                if not self.reference:
                    self.reference = self.state.put("refs", "reference", result["run_id"])
                good.append((plan, result))
        good.sort(key=lambda x: x[1]["mean_ms"])
        if len(good) > 1:
            (a, x), (b, y) = good[:2]
            if y["mean_ms"] - x["mean_ms"] <= max(
                self.measurement["min_delta_ms"], x["within_run_sd_ms"], y["within_run_sd_ms"]
            ):
                try:
                    tie = self.series(a, b, "baseline_tie", reserve=1)
                    if tie and mean(tie["control_ms"]) > mean(tie["candidate_ms"]):
                        good[0], good[1] = good[1], good[0]
                except BudgetExhausted:
                    self.note("tie", "unresolved_tie", reason="budget")
        return good

    def proposals(self, plan, measured, reserve, focus=None):
        pid = plan["plan_id"]
        profile = self.run(plan, "profile", "inspect", reserve=reserve)
        if not profile["valid"]:
            self.note("trace-" + pid, "missing_evidence", reason=profile["reason"])
            return []
        try:
            trace = profile["trace"]
            request = trace.get("measurement_request")
            if request:
                # One bounded supplementary capture per starting point. Requests cannot
                # change the workload, command, devices or length of the training run.
                scope = design.capture_scope(self.task, request)
                self.note(
                    "observe-" + pid,
                    "supplement",
                    reason=request["reason"],
                    capture=scope,
                    source=profile["run_id"],
                )
                detail = self.run(
                    plan,
                    "profile",
                    "supplement",
                    reserve=reserve,
                    follow_up_of=profile["run_id"],
                    capture=scope,
                )
                if not detail["valid"]:
                    self.note("trace-" + pid, "missing_evidence", reason=detail["reason"])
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
            self.note("trace-" + pid, "missing_evidence", reason=str(e))
            return []
        key = "diagnose-" + pid
        if self.policy or self.state.get("choices", key):
            by_id = {o["opportunity_id"]: o for o in items}
            evidence = design.event_index(trace)
            switches = self.search.get("switch_extra_gib", {})
            ids = self.choose(
                key,
                "diagnose",
                by_id,
                evidence=evidence,
                allowed_switches=list(switches) if evidence else [],
                focus=focus,
                profile_run_id=profile["run_id"],
                capture=profile["capture"],
                edits=plan["edits"],
                recompute=plan["config"]["train"]["model"].get("recompute"),
                layout=plan["layout"],
                measurement=measured,
            )
            items = [by_id[k] for k in ids]
            decision = self.state.get("choices", key)
            proposal = decision.get("proposal")
            if proposal:
                switch = proposal["switch"]
                suggestion = dict(
                    name="agent-" + switch,
                    type="schedule",
                    level="distributed",
                    source=proposal["event_id"],
                    observation=decision["reason"],
                    edits={switch: True},
                    extra_gib=switches[switch],
                )
                items.extend(
                    design.attribute(plan, dict(profile, trace={"opportunities": [suggestion]}))
                )
        for o in items:
            self.state.put("opportunities", o["opportunity_id"], o)
        if not items:
            self.note(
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
                self.note(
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
                self.note(
                    "queue-" + key,
                    "needs_evidence" if pred["memory"] == "unknown" else "over_capacity",
                    plan_id=key,
                    reason=pred,
                )
                continue
            self.seen.add(child["config_id"])
            self.freeze(child)
            proposals.append((child, pred))
        return proposals

    def validate(self, child, pred, parent, base, best):
        pid = child["plan_id"]
        controls = {p["plan_id"]: p for p in (parent, base, best)}
        # Include a clean, independent final comparison in the reserve.
        smoke = self.run(
            child, "smoke", "trial-smoke", reserve=1 + self.pair_cost * (len(controls) + 1)
        )
        if not smoke["valid"]:
            self.note("trial-" + pid, "invalid", run_id=smoke["run_id"], reason=smoke["reason"])
            return None
        trial = self.run(child, "trial", "trial", reserve=self.pair_cost * (len(controls) + 1))
        if not trial["valid"]:
            self.note("trial-" + pid, "invalid", run_id=trial["run_id"], reason=trial["reason"])
            return None
        self.state.put(
            "feedback",
            pid,
            dict(
                plan_id=pid,
                run_id=trial["run_id"],
                residual_ms=None
                if pred["predicted_ms"] is None
                else trial["mean_ms"] - pred["predicted_ms"],
                peak_delta_gib=[x - y for x, y in zip(trial["peak_gib"], pred["peak_gib"])],
            ),
        )
        comparisons = {}
        for control_id, control in controls.items():
            result = self.series(control, child, "candidate", reserve=self.pair_cost)
            if not result:
                return None
            comparisons[control_id] = result
        wins = all(comparisons[p["plan_id"]]["stable"] for p in (base, best))
        self.note(
            "verify-" + pid,
            "verified" if wins else "inconclusive",
            plan_id=pid,
            comparisons=[r["series_id"] for r in comparisons.values()],
        )
        return trial if wins else None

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
            self.note(
                "reorder-" + completed["plan_id"],
                "reorder",
                order=order.copy(),
                source=feedback["run_id"],
            )

    def optimize(self, starts):
        base = best = starts[0][0]
        candidates = 0
        for depth in range(self.search["max_depth"]):
            if not starts or candidates >= self.search["max_candidates"]:
                break
            branches = {p["plan_id"]: (p, m) for p, m in starts}
            review = self.review_experiments(f"review-{depth}")
            order = self.choose(
                f"branches-{depth}",
                "attribute",
                {
                    pid: dict(
                        layout=p["layout"],
                        ms=m["mean_ms"],
                        peak=m["peak_gib"],
                        run_id=m["run_id"],
                        headroom_gib=m["headroom_gib"],
                        within_run_sd_ms=m["within_run_sd_ms"],
                    )
                    for pid, (p, m) in branches.items()
                },
                best=best["plan_id"],
                review=review,
                feedback=self.state.rows("feedback"),
            )
            focus = self.state.get("choices", f"branches-{depth}")["reason"]
            queue = {}
            for pid in order:
                try:
                    # Once a runnable candidate exists, don't spend its validation
                    # reserve on another branch's profile.
                    reserve = (
                        2 * self.pair_cost + 2 if queue else (self.pair_cost if best != base else 1)
                    )
                    for p, pred in self.proposals(*branches[pid], reserve=reserve, focus=focus):
                        queue[p["plan_id"]] = (p, pred)
                except BudgetExhausted:
                    break
            ranked = sorted(queue, key=lambda pid: -queue[pid][1]["priority"])
            parents = {}
            for pid in sorted({p["parent_plan_id"] for p, _ in queue.values()}):
                parent, measurement = branches[pid]
                diagnosis = self.state.get("choices", "diagnose-" + pid)
                parents[pid] = dict(
                    edits=parent["edits"],
                    run_id=measurement["run_id"],
                    mean_ms=measurement["mean_ms"],
                    headroom_gib=measurement["headroom_gib"],
                    diagnosis=diagnosis["reason"] if diagnosis else None,
                )
            order = self.choose(
                f"queue-{depth}",
                "design",
                {
                    pid: dict(
                        prediction=queue[pid][1],
                        edits=queue[pid][0]["edits"],
                        parent_plan_id=queue[pid][0]["parent_plan_id"],
                        layout=queue[pid][0]["layout"],
                        opportunities=queue[pid][0]["opportunities"],
                    )
                    for pid in ranked
                },
                parents=parents,
                opportunities={
                    oid: self.state.get("opportunities", oid)
                    for oid in sorted({o for p, _ in queue.values() for o in p["opportunities"]})
                },
                feedback=self.state.rows("feedback"),
            )
            starts = []
            order = order.copy()
            while order and candidates < self.search["max_candidates"]:
                pid = order.pop(0)
                child, pred = queue[pid]
                parent = branches[child["parent_plan_id"]][0]
                try:
                    trial = self.validate(child, pred, parent, base, best)
                except BudgetExhausted:
                    self.note(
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

    def finish(self, plan, outcome):
        self.review_experiments("review-final")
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
            if self.worker.live:
                from .adapters.ascend_pair import discover

                facts = discover(self.task)
            else:
                facts = self.task["cluster"]
            self.state.put("facts", "cluster", facts)
            publish(self.state.root / "facts/cluster.json", facts)
            if not self.state.get("refs", "start"):
                self.state.put("refs", "start", time.time())
            starts = self.screen()
            if not starts:
                return self.finish(None, "blocked_no_baseline")
            base = starts[0][0]
            self.state.put("refs", "baseline", base["plan_id"])
            best = self.optimize(starts)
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
