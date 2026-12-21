"""Explicit, restartable training measurements and evidence checks. No model or worker loop."""

from __future__ import annotations

import re
import time
import uuid
from statistics import mean

from . import design, layouts
from .records import Records, select
from .runner import BudgetExhausted, ExperimentWorker, Pending
from .state import Conflict, digest, publish, read
from .task import require
from .verify import compare, related_predictions


class Tools(Records):
    def __init__(self, state, *, reader=None):
        super().__init__(state, reader=reader)
        self.worker = ExperimentWorker(state)

    def initialize(self):
        """Discover only the resources declared for this task. Never submit training."""
        if not self.state.get("refs", "start"):
            self.state.put("refs", "start", time.time())
        if self.h100:
            self.h100_facts()
        elif not self.state.get("facts", "cluster"):
            facts = self.task["cluster"]
            if self.worker.live:
                from .adapters.ascend_pair import discover

                facts = discover(self.task)
            self.state.put("facts", "cluster", facts)
            publish(self.state.root / "facts/cluster.json", facts)
        return self.state.status()

    def note(self, key, action, **data):
        return self.state.put("decisions", key, dict(action=action, **data))

    def run(self, plan, kind, key, **kw):
        """Execute only the named measurement. A missing reference never launches another job."""
        reference = self.state.get("refs", "reference")
        if kind == "screen_reference":
            reference = None
        if kind == "reproduce" or (kind == "retest" and key.partition("/")[0] != "baseline_tie"):
            if "screen" in self.measurement and not self.state.get("refs", "independent"):
                reference = self.state.get("refs", "formal_reference")
                require(reference, "missing formal reference")
        return self.worker.execute(plan, kind, key, reference, **kw)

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

    def series(self, control, candidate, label, reserve=0, *, request_id=None):
        series_id = (
            "s-" + digest([control["plan_id"], candidate["plan_id"], label, request_id])[:16]
        )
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
        result = self.state.put(
            "comparisons", series_id, dict(result, series_id=series_id, purpose=label)
        )
        self.record_residual(candidate, result)
        return result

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

    def trial(self, child, pred, reserve=0, label="trial"):
        trial = self.run(child, "trial", label, reserve=reserve)
        if not trial["valid"]:
            self.record_failure(child, pred, trial)
            return None
        pid = child["plan_id"]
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
        self.state.put("feedback", trial["run_id"], feedback)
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

    def record_failure(self, plan, pred, run):
        reason = run["reason"]
        if pred and (reason.lower().startswith("oom") or "out of memory" in reason.lower()):
            self._review(plan, pred, run["kind"], "capacity", run_id=run["run_id"], failure=reason)

    def record_residual(self, child, parent):
        if parent["control"] != child["parent_plan_id"]:
            return
        pid = child["plan_id"]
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

    def finish(self, plan, outcome, reason):
        """Persist an already checked result and its provenance in a single transaction."""
        pid = plan["plan_id"] if plan else None
        self.state.commit(
            [
                ("refs", "best", pid),
                ("refs", "outcome", outcome),
                ("refs", "end", time.time()),
                (
                    "decisions",
                    "finish",
                    dict(action="finish", plan_id=pid, reason=reason, outcome=outcome),
                ),
            ]
        )
        return self.state.status()

    def independent(self):
        """One explicit reproduction of an exported plan. No search, promotion or fallback."""
        if self.state.get("refs", "outcome"):
            return self.state.status()
        self.initialize()
        ref_id = self.state.get("refs", "reference")
        ref = self.state.get("references", ref_id)
        if not ref or len(ref.get("updates", [])) != (
            self.measurement["warmup_updates"] + self.measurement["timed_updates"]
        ):
            return self.finish(None, "blocked_reference", "missing full reference")
        if self.h100:
            facts = self.state.get("facts", "cluster")
            if ref["devices"] != facts["devices"] or ref["entry_id"] != facts["inventory"]["entry"]:
                return self.finish(None, "blocked_reproduction", "reproduction identity mismatch")
        plan = self.plan(self.state.get("refs", "independent"))
        result = self.run(plan, "reproduce", "independent")
        if result["valid"]:
            return self.finish(plan, "reproduced", result["run_id"])
        return self.finish(None, "blocked_reproduction", result["reason"])

    def _layout(self, req):
        layout = req["layout"]
        edits = req.get("edits", {})
        require(
            isinstance(layout, dict) and set(layout) == set(layouts.FIELDS) | {"mbs"},
            "specify all six layout axes",
        )
        require(isinstance(edits, dict) and "patch" not in edits, "unpatched entry required")
        require(self.h100 or not edits, "this backend screens layouts only")
        plan = layouts.make_plan(self.task, layouts.check_layout(self.task, layout), edits)
        starts = {p["plan_id"] for p in self.state.rows("plans") if not p["parent_plan_id"]}
        require(len(starts | {plan["plan_id"]}) <= self.search["max_layouts"], "layout limit")
        return dict(plan_id=self.freeze(plan))

    def _baseline(self, req):
        pid = self.plan(req["plan_id"])["plan_id"]
        require(not self.baseline or pid == self.baseline, "baseline already frozen")
        require(self.measurements(pid, "screen"), "baseline requires a valid screen")
        attempted = {
            digest(self.plan(r["plan_id"])["layout"])
            for r in self.state.rows("experiments")
            if r["kind"] in ("smoke", "screen_reference", "screen")
            and not self.plan(r["plan_id"])["parent_plan_id"]
        }
        require(len(attempted) >= self.search["min_layouts"], "insufficient distinct layouts")
        return dict(baseline=self.state.put("refs", "baseline", pid))

    def _measure(self, req):
        plan = self.plan(req["plan_id"])
        pid, kind, key = plan["plan_id"], req["kind"], "tool-" + req["id"]
        require(
            kind
            in (
                "smoke",
                "screen_reference",
                "screen",
                "profile",
                "trial",
                "reference",
                "reproduce",
            ),
            "unsupported measurement",
        )
        if kind != "profile":
            require("capture" not in req and "follow_up_of" not in req, "unexpected profile fields")
        short = self.state.get("refs", "reference")
        if kind not in ("smoke", "screen_reference"):
            require(short, "missing short reference")
        if kind in ("screen_reference", "screen", "reference"):
            require(
                not plan["parent_plan_id"] and "patch" not in plan["edits"],
                "unpatched layout required",
            )
        slot = {"screen_reference": "reference", "reference": "formal_reference"}.get(kind)
        if slot:
            if kind == "reference":
                require(
                    "screen" in self.measurement,
                    "single-window reference already covers formal measurements",
                )
                require(
                    self.state.get("experiments", short)["plan_id"] == pid,
                    "trusted layout mismatch",
                )
            saved = self.state.get("refs", slot)
            if saved:
                row = self.state.get("experiments", saved)
                require(row["purpose"] == key and row["plan_id"] == pid, "reference already frozen")
                return self._summary(row)
        fields = {}
        if kind in ("profile", "reproduce"):
            require(self.measurements(pid), "valid screen or trial required")
        if kind == "profile":
            if "capture" in req:
                fields["capture"] = design.capture_scope(
                    self.task, dict(req["capture"], reason=req["reason"])
                )
            if "follow_up_of" in req:
                prior = self.state.get("experiments", req["follow_up_of"])
                require(
                    prior and prior["kind"] == "profile" and prior["plan_id"] == pid,
                    "invalid follow-up",
                )
                fields["follow_up_of"] = prior["run_id"]
        pred = self.state.get("predictions", pid)
        if kind == "trial":
            require(pred and pred["memory"] == "fits", "missing candidate capacity evidence")
            self.trial(plan, pred, label=key)
            row = next(r for r in self.state.rows("experiments") if r["purpose"] == key)
        else:
            row = self.run(plan, kind, key, **fields)
            if not row["valid"]:
                self.record_failure(plan, pred, row)
        if slot and row["valid"]:
            self.state.put("refs", slot, row["run_id"])
        return self._summary(row)

    @staticmethod
    def _summary(row):
        return select(
            row,
            "run_id",
            "plan_id",
            "kind",
            "valid",
            "reason",
            "diagnostics",
            "errors",
            "window",
            "mean_ms",
            "within_run_sd_ms",
            "peak_gib",
            "headroom_gib",
            "device_seconds",
            "tokens_s",
            "mfu_pct",
            "tflops_per_gpu",
            "capture",
        )

    def _compare(self, req):
        control, candidate = self.plan(req["control"]), self.plan(req["candidate"])
        label = req["purpose"]
        require(label in ("baseline_tie", "candidate", "delivery"), "unknown comparison purpose")
        require(control["config_id"] != candidate["config_id"], "identical configurations")
        for plan in (control, candidate):
            require(
                self.measurements(plan["plan_id"], "screen" if label == "baseline_tie" else None),
                "missing comparable measurement",
            )
        result = self.series(control, candidate, label, request_id=req["id"])
        if result is None:
            return dict(valid=False, failure=self._summary(self.state.rows("experiments")[-1]))
        return dict(valid=True, **result)

    def _proof(self, key, purpose, pid):
        require(isinstance(key, str), "expected comparison id")
        proof = self.state.get("comparisons", key)
        require(
            proof and proof["purpose"] == purpose and proof["candidate"] == pid and proof["stable"],
            "missing stable paired evidence",
        )
        return proof

    def _promote(self, req):
        pid = self.plan(req["plan_id"])["plan_id"]
        saved = self.state.get("promotions", req["id"])
        if saved:
            return saved
        require(
            self.baseline and pid != self.leader, "need a frozen baseline and a different candidate"
        )
        ids = req["series_ids"]
        require(isinstance(ids, list) and ids, "provide comparison ids")
        controls = {self._proof(key, "candidate", pid)["control"] for key in ids}
        require(
            {self.baseline, self.leader} <= controls, "need evidence against baseline and incumbent"
        )
        return self.state.put(
            "promotions", req["id"], dict(plan_id=pid, previous=self.leader, series_ids=ids)
        )

    def _finish(self, req):
        outcome = req["outcome"]
        if isinstance(outcome, str) and re.fullmatch(r"blocked_[a-z_]+", outcome):
            require(
                not {"plan_id", "run_id", "series_id"} & req.keys(),
                "blocked result cannot deliver a plan",
            )
            return self.finish(None, outcome, req["reason"])
        require(
            self.baseline and outcome in ("baseline_only", "stable_speedup"), "invalid delivery"
        )
        plan = self.plan(req["plan_id"])
        pid = plan["plan_id"]
        row = self.state.get("experiments", req["run_id"])
        require(
            row and row["kind"] == "reproduce" and row["valid"] and row["plan_id"] == pid,
            "missing valid reproduction",
        )
        if outcome == "baseline_only":
            require(pid == self.baseline and "series_id" not in req, "not the frozen baseline")
        else:
            require(
                pid == self.leader and pid != self.baseline, "promote the selected candidate first"
            )
            proof = self._proof(req["series_id"], "delivery", pid)
            require(proof["control"] == self.baseline, "delivery requires the frozen baseline")
            order = [r["run_id"] for r in self.state.rows("experiments")]
            require(
                order.index(row["run_id"]) > max(order.index(rid) for rid in proof["run_ids"]),
                "reproduction predates delivery comparison",
            )
        return self.finish(plan, outcome, req["reason"])

    def verify_receipts(self):
        for row in self.state.rows("experiments"):
            rid = row["run_id"]
            if (
                digest(read(self.state.root / "runs" / rid / "receipt.json"))
                != row["receipt_digest"]
            ):
                raise Conflict(f"receipt changed for {rid}")

    def unfinished(self):
        done = {row["id"] for row in self.state.rows("turns")}
        return [r for r in self.state.rows("requests") if r["id"] not in done]

    def apply(self, request):
        """Journal one caller-selected operation. An identical retry reuses its result."""
        with self.state.writer():
            return self._apply(request)

    def _apply(self, req):
        require(isinstance(req, dict), "expected one request")
        require(
            not self.state.get("refs", "mode") and not self.state.get("refs", "offline_fixture"),
            "legacy or test ledger, use its original driver",
        )
        key, action = req["id"], req["action"]
        require(
            isinstance(key, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", key), "invalid request id"
        )
        require(isinstance(req.get("reason"), str) and req["reason"].strip(), "reason required")
        self.verify_receipts()
        saved = self.state.get("requests", key)
        if saved and digest(saved) != digest(req):
            raise Conflict("request id already used with different inputs")
        turn = self.state.get("turns", key)
        if turn:
            if "rejected" in turn:
                raise ValueError(turn["rejected"])
            return turn["result"]
        require(not self.state.get("refs", "independent"), "independent reproduction only")
        require(
            self.state.get("facts", "cluster"),
            "resource discovery incomplete, resume initialization",
        )
        if self.state.get("refs", "outcome"):
            # A process may have exited after publishing the final result.
            require(saved and action == "finish", "experiment closed")
        require(not self.unfinished() or saved, "resume unfinished request first")
        require(not self.state.status()["pending"] or saved, "unresolved training order")
        if action != "finish" and not saved:
            require(len(self.state.rows("turns")) < self.search["max_decisions"], "decision limit")
        fields = {
            "layout": "layout edits",
            "baseline": "plan_id",
            "measure": "plan_id kind capture follow_up_of",
            "compare": "control candidate purpose",
            "attribute": "plan_id run_id points measurement_request",
            "design": "plan_id opportunities edits layout estimate validation module replacement",
            "promote": "plan_id series_ids",
            "finish": "outcome plan_id run_id series_id",
        }
        require(isinstance(action, str) and action in fields, "unknown operation")
        require(
            set(req) <= {"id", "reason", "action", "task_id", *fields[action].split()},
            "unknown request fields",
        )
        if "task_id" in req:
            require(req["task_id"] == self.task["task_id"], "task mismatch")
        self.state.put("requests", key, req)
        turn = dict(id=key, action=action, reason=req["reason"])
        try:
            if action == "attribute":
                result = self.attribute(req, req)
            elif action == "design":
                result = self.design(req, req)
            elif action == "finish" and self.state.get("refs", "outcome"):
                result = self.state.status()
            else:
                result = getattr(self, "_" + action)(req)
        except (ValueError, KeyError, TypeError, BudgetExhausted) as exc:
            if self.state.status()["pending"] or isinstance(exc, Conflict):
                raise
            self.state.put(
                "turns", key, dict(turn, rejected=str(exc), result=dict(rejected=str(exc)))
            )
            raise
        self.state.put("turns", key, dict(turn, result=result))
        return result

    def resume(self):
        """Recover only the outstanding request or explicitly started reproduction."""
        with self.state.writer():
            if self.state.get("refs", "independent"):
                return self.independent()
            pending = self.unfinished()
            if self.state.get("refs", "outcome") and not pending:
                return self.state.status()
            if self.state.get("refs", "mode") or self.state.get("refs", "offline_fixture"):
                raise ValueError("legacy or test ledger, use its original driver")
            require(len(pending) <= 1, "conflicting unfinished requests")
            if pending:
                return self._apply(pending[0])
            if self.state.status()["pending"]:
                raise Pending("order has no matching request, reconcile before continuing")
            return self.initialize()
