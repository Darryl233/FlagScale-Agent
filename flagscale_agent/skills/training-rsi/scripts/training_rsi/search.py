"""The coordinator decides each next action. Only validated actions can change search state."""

from __future__ import annotations

import json
import time
from statistics import mean

from . import design, hints, layouts, patches
from .isolation import evidence_file, local_path
from .runner import BudgetExhausted
from .state import Conflict, digest, publish
from .task import require


def select(row, *keys):
    return {k: row[k] for k in keys if k in row}


class AgentSearch:
    def __init__(self, controller):
        self.executor = controller
        self.state = controller.state
        self.task = controller.task
        self.search = controller.search
        self.h100 = self.task["cluster"]["backend"] == "h100_ssh"
        self.candidates = []
        for raw in layouts.initial_layouts(self.task):
            try:
                layout = layouts.check_layout(self.task, raw)
            except ValueError:
                continue
            if layout not in self.candidates:
                self.candidates.append(layout)
        self.executor.reference = self.state.get("refs", "reference")

    def plan(self, pid):
        require(isinstance(pid, str), "expected a plan_id string")
        plan = self.state.get("plans", pid)
        require(plan, f"unknown plan {pid}")
        return plan

    @property
    def baseline(self):
        return self.state.get("refs", "baseline")

    @property
    def leader(self):
        wins = self.state.rows("promotions")
        return wins[-1]["plan_id"] if wins else self.baseline

    def measurements(self, pid, kind=None):
        return [
            r
            for r in self.state.rows("experiments")
            if r["plan_id"] == pid
            and r["valid"]
            and (r["kind"] == kind if kind else r["kind"] in ("screen", "trial"))
        ]

    def snapshot(self, key, job):
        role = job["role"]
        state = self.state
        plans = state.rows("plans")
        runs = state.rows("experiments")
        files = {}

        def expose(name, data):
            boundary = state.root / "evidence"
            path = local_path(boundary, boundary / name)
            if not path.exists():
                publish(
                    path,
                    data
                    if isinstance(data, str)
                    else json.dumps(data, ensure_ascii=False, indent=2),
                )
            elif isinstance(data, str):
                # A resume must present the frozen guide, source and patch text.
                if evidence_file(boundary, path).read_bytes() != data.encode("utf-8"):
                    raise Conflict(f"frozen evidence changed: {name}")
            files[name] = str(path)

        if "guide" in self.task:
            expose("task/guide.md", self.task["guide"]["text"])
        sources = {**self.search.get("sources", {}), **self.search.get("editable_modules", {})}
        for module, spec in sources.items():
            expose("source/" + module, spec["text"])
        for plan in plans:
            train = plan["config"]["train"]
            expose(
                "config/" + plan["plan_id"],
                dict(
                    model=select(
                        train["model"],
                        "micro_batch_size",
                        "global_batch_size",
                        "recompute",
                        "num_layers",
                        "hidden_size",
                        "num_attention_heads",
                        "num_experts",
                        "seq_length",
                        "ffn_hidden_size",
                        "num_query_groups",
                        "moe_router_topk",
                    ),
                    system=select(
                        train["system"],
                        *layouts.FIELDS.values(),
                        "precision",
                        "sequence_parallel",
                        "overlap_grad_reduce",
                        "overlap_param_gather",
                        "tp_comm_overlap",
                        "use_distributed_optimizer",
                    ),
                ),
            )
            if name := plan["edits"].get("patch"):
                expose("patch/" + plan["plan_id"], self.search["patches"][name]["diff"])
        for run in runs:
            if run.get("trace"):
                expose("trace/" + run["run_id"], run["trace"])
        for row in state.rows("turns"):
            expose("history/" + row["id"], row)
        model = {
            **self.task.get("template", {}).get("train", {}).get("model", {}),
            **self.task["model"],
        }
        status = state.status()
        view = dict(
            id=key,
            role=role,
            backend=self.task["cluster"]["backend"],
            assignment=job,
            model=select(
                model,
                "seq_length",
                "precision",
                "hidden_size",
                "num_attention_heads",
                "num_experts",
                "num_layers",
                "recompute",
            ),
            global_batch_size=self.task["update"]["global_batch_size"],
            cluster=select(
                self.task["cluster"], "backend", "world_size", "capacity_gib", "topology"
            ),
            numerics=self.task["numerics"],
            measurement=self.task["measurement"],
            limits=select(
                self.search,
                "max_candidates",
                "max_depth",
                "min_layouts",
                "max_layouts",
                "max_decisions",
                "estimate_s",
                "margin_gib",
                "target_ms",
                "profile_ranks",
                "switch_extra_gib",
                "selective_extra_gib",
            ),
            budget=self.task.get("budget", {}),
            used=dict(
                decisions=len(state.rows("turns")),
                runs=status["runs"],
                device_hours=status["device_hours"],
                wall_seconds=round(time.time() - state.get("refs", "start"), 2),
            ),
            reference=self.executor.reference,
            baseline=self.baseline,
            best=self.leader,
            plans=[
                select(p, "plan_id", "parent_plan_id", "layout", "edits", "opportunities", "depth")
                for p in plans
            ],
            runs=[
                select(
                    r,
                    "plan_id",
                    "run_id",
                    "kind",
                    "valid",
                    "reason",
                    "diagnostics",
                    "mean_ms",
                    "within_run_sd_ms",
                    "headroom_gib",
                    "peak_gib",
                    "capture",
                    "errors",
                    "series_id",
                    "arm",
                    "pair_index",
                )
                for r in runs
            ],
            opportunities=state.rows("opportunities"),
            predictions=state.rows("predictions"),
            feedback=state.rows("feedback"),
            comparisons=state.rows("comparisons"),
            recent=state.rows("turns")[-4:],
            files=files,
            editable_modules=list(self.search.get("editable_modules", {})),
            patches=[
                dict(name=name, **select(spec, "module", "extra_gib", "observation"))
                for name, spec in self.search.get("patches", {}).items()
            ],
            knowledge=hints.lookup(self.executor.reader, self.task, role, assignment=job),
        )
        if self.h100:
            facts = state.get("facts", "cluster")
            view["model"] = dict(self.task["model"])
            view["update"] = dict(self.task["update"])
            view["initial_state"] = dict(self.task["initial_state"])
            view["input_id"] = digest(facts["inventory"])
            view["cluster"].update(select(facts, "nodes", "topology", "capabilities"))
            view["execution_options"] = sorted(
                layouts.SWITCHES
                | layouts.ENV.keys()
                | {"recompute", "moe_token_dispatcher_type", "attention_backend"}
            )
            view["formal_reference"] = state.get("refs", "formal_reference")
            view["feedback_to_review"] = state.rows("reviews")[-12:]
        elif self.candidates and not self.baseline:
            view["layout_examples"] = [
                select(layout, *layouts.FIELDS, "mbs") for layout in self.candidates[:16]
            ]
        if pid := job.get("plan_id"):
            plan = self.plan(pid)
            view["recompute"] = (
                plan["edits"] if self.h100 else plan["config"]["train"]["model"]
            ).get("recompute")
            if role == "design":
                view["prior_evidence"] = [
                    dict(run_id=r["run_id"], suggestions=r["trace"].get("opportunities", []))
                    for r in runs
                    if r["plan_id"] == pid and "trace" in r
                ]
            if rid := job.get("run_id"):
                run = state.get("experiments", rid)
                require(run and run["plan_id"] == pid, "run and plan mismatch")
                trace = run.get("trace", {})
                view.update(
                    evidence=design.event_index(trace, preview=True),
                    suggestions=trace.get("opportunities", []),
                    measurement_request=trace.get("measurement_request"),
                )
        return view

    def ask(self, key, jobs):
        """Persist exactly the inputs and decisions before applying any side effect."""
        saved = self.state.get("choices", key)
        if saved:
            return saved["answers"]
        packet = self.state.get("briefs", key)
        if not packet:
            packet = [self.snapshot(f"{key}-{i}", job) for i, job in enumerate(jobs)]
            self.state.put("briefs", key, packet)
        answers = self.executor.policy.batch(packet)
        require(len(answers) == len(jobs), "incomplete answers")
        self.state.put("choices", key, dict(roles=[j["role"] for j in jobs], answers=answers))
        return answers

    def screen(self, requested):
        if self.executor.worker.live:
            return self.screen_live(requested)
        require(not self.baseline, "baseline already frozen")
        require(isinstance(requested, list) and requested, "provide at least one layout")
        require(self.candidates, "missing trusted reference layout")
        chosen = [self.candidates[0]] if not self.executor.reference else []
        for raw in requested:
            require(isinstance(raw, dict), "expected a layout object")
            layout = layouts.check_layout(self.task, raw)
            if layout not in chosen:
                chosen.append(layout)
        plans = [layouts.make_plan(self.task, layout) for layout in chosen]
        ids = {p["plan_id"] for p in self.state.rows("plans") + plans}
        require(len(ids) <= self.search["max_layouts"], "layout limit")
        results = []
        for plan in plans:
            self.executor.freeze(plan)
            smoke = self.executor.run(plan, "smoke", "screen-smoke", reserve=2)
            if not smoke["valid"]:
                results.append(smoke["run_id"])
                if not self.executor.reference:
                    break
                continue
            result = self.executor.run(plan, "screen", "initial", reserve=1)
            results.append(result["run_id"])
            if not self.executor.reference:
                if not result["valid"]:
                    break
                self.executor.reference = self.state.put("refs", "reference", result["run_id"])
        return dict(screened=results)

    def screen_live(self, requested):
        """The coordinator supplies the partitions, including the trusted short run."""
        require(isinstance(requested, list) and requested, "provide proposed layouts")
        existing = {p["plan_id"] for p in self.state.rows("plans") if not p["parent_plan_id"]}
        results = []
        for spec in requested:
            try:
                require(isinstance(spec, dict), "expected a layout object")
                raw = dict(spec)
                edits = raw.pop("edits", {})
                require(
                    isinstance(edits, dict) and "patch" not in edits,
                    "screen requires an unpatched entry",
                )
                require(set(layouts.FIELDS) | {"mbs"} <= raw.keys(), "specify all axes and mbs")
                require(self.h100 or not edits, "this backend screens layouts only")
                layout = layouts.check_layout(self.task, raw)
                plan = layouts.make_plan(self.task, layout, edits)
                require(
                    len(existing | {plan["plan_id"]}) <= self.search["max_layouts"], "layout limit"
                )
            except (ValueError, TypeError, KeyError) as error:
                results.append(dict(rejected=str(error), proposed=spec))
                continue
            self.executor.freeze(plan)
            existing.add(plan["plan_id"])
            smoke = self.executor.run(plan, "smoke", "screen-smoke", reserve=2)
            if not smoke["valid"]:
                results.append(smoke["run_id"])
                continue
            if not self.executor.reference:
                ref = self.executor.run(plan, "screen_reference", "trusted-screen", reserve=2)
                if not ref["valid"]:
                    results.append(ref["run_id"])
                    continue
                self.executor.reference = self.state.put("refs", "reference", ref["run_id"])
            result = self.executor.run(plan, "screen", "initial", reserve=1)
            results.append(result["run_id"])
        return dict(screened=results)

    def diverse_screen(self):
        attempted = {
            r["plan_id"]
            for r in self.state.rows("experiments")
            if r["kind"] in ("smoke", "screen", "screen_reference")
        }
        return len(
            {
                digest(self.plan(pid)["layout"])
                for pid in attempted
                if not self.plan(pid)["parent_plan_id"]
            }
        ) >= self.search.get("min_layouts", 1)

    def lock_baseline(self):
        if self.baseline:
            return self.baseline
        rows = sorted(
            (r for r in self.state.rows("experiments") if r["valid"] and r["kind"] == "screen"),
            key=lambda r: r["mean_ms"],
        )
        require(rows, "no valid screen measurements")
        if self.executor.worker.live:
            require(
                self.diverse_screen(), "try different work partitions before selecting a baseline"
            )
        first = rows[0]
        if len(rows) > 1:
            second = rows[1]
            if second["mean_ms"] - first["mean_ms"] <= max(
                self.task["measurement"]["min_delta_ms"],
                first["within_run_sd_ms"],
                second["within_run_sd_ms"],
            ):
                try:
                    tie = self.executor.series(
                        self.plan(first["plan_id"]),
                        self.plan(second["plan_id"]),
                        "baseline_tie",
                        reserve=1,
                    )
                    if tie and mean(tie["candidate_ms"]) < mean(tie["control_ms"]):
                        first = second
                except BudgetExhausted:
                    self.executor.note("tie", "unresolved_tie", reason="budget")
        return self.state.put("refs", "baseline", first["plan_id"])

    def attribute(self, job, answer):
        plan = self.plan(job["plan_id"])
        run = self.state.get("experiments", job["run_id"])
        require(run and run["plan_id"] == plan["plan_id"], "invalid evidence run")
        trace = run.get("trace", {})
        evidence = design.event_index(trace)
        points = []
        for raw in answer.get("points", []):
            # The attribution worker commits findings, not runnable changes or cost claims.
            point = select(
                raw,
                "name",
                "source",
                "observation",
                "level",
                "type",
                "hypothesis",
                "conditions",
                "requires",
                "conflicts",
            )
            require(
                point["source"] in evidence or point["source"] == run["run_id"], "unobserved event"
            )
            points.append(point)
        items = design.attribute(plan, dict(run, trace={"opportunities": points}))
        request = answer.get("measurement_request")
        if request:
            design.capture_scope(self.task, request)
        self.state.commit([("opportunities", o["opportunity_id"], o) for o in items])
        return dict(opportunities=[o["opportunity_id"] for o in items], measurement_request=request)

    def design(self, job, answer):
        parent = self.plan(job["plan_id"])
        measured = self.measurements(parent["plan_id"])
        require(measured, "parent needs a valid screen or trial")
        ids = answer["opportunities"]
        require(
            isinstance(ids, list)
            and ids
            and all(isinstance(i, str) for i in ids)
            and len(ids) == len(set(ids)),
            "missing or duplicate opportunities",
        )
        require(
            isinstance(answer.get("validation"), str) and answer["validation"].strip(),
            "missing validation criteria",
        )
        points = [self.state.get("opportunities", oid) for oid in ids]
        require(
            all(p and p["start_plan_id"] == parent["plan_id"] for p in points),
            "revalidate opportunities on this parent",
        )
        names = {p["name"] for p in points}
        for p in points:
            require(
                set(p.get("requires", [])) <= names
                and not names.intersection(p.get("conflicts", [])),
                "unmet dependency or conflicting opportunities",
            )
        depth = parent.get("depth", 0) + 1
        require(depth <= self.search["max_depth"], "depth limit")
        require(isinstance(answer.get("edits", {}), dict), "expected an edits object")
        edits = dict(answer.get("edits", {}))
        if "module" in answer:
            module = answer["module"]
            spec = self.search.get("editable_modules", {}).get(module)
            require(spec and "patch" not in edits, "undeclared editable module")
            patch = patches.from_text(
                module,
                spec["text"],
                answer["replacement"],
                dict(spec, observation=answer["reason"]),
            )
            name = "draft-" + digest(patch)[:16]
            self.state.put("generated_patches", name, dict(name=name, patch=patch))
            self.search.setdefault("patches", {})[name] = patch
            edits["patch"] = name
        layout = parent["layout"]
        if "layout" in answer:
            require(self.h100, "layout changes unsupported on this backend")
            require(
                isinstance(answer["layout"], dict)
                and set(answer["layout"]) == set(layouts.FIELDS) | {"mbs"},
                "specify all axes and mbs",
            )
            layout = layouts.check_layout(self.task, answer["layout"])
        require(edits or layout != parent["layout"], "empty design")
        child = layouts.make_plan(self.task, layout, edits, parent, ids)
        child["depth"] = depth
        pid = child["plan_id"]
        if self.state.get("plans", pid):
            return dict(plan_id=pid)
        existing = self.state.rows("plans")
        require(
            all(p["config_id"] != child["config_id"] for p in existing), "duplicate configuration"
        )
        require(
            sum(bool(p["parent_plan_id"]) for p in existing) < self.search["max_candidates"],
            "candidate limit",
        )

        # Keep estimates grounded in this task. Models cannot declare arbitrary zero-cost changes.
        runs = {p["evidence_run_id"] for p in points}
        trace = (
            self.state.get("experiments", next(iter(runs))).get("trace", {})
            if len(runs) == 1
            else {}
        )
        costs = []
        for key, value in edits.items():
            require(parent["edits"].get(key) != value, "unchanged edit")
            if self.h100:
                continue
            matching = [s for s in trace.get("opportunities", []) if s.get("edits") == {key: value}]
            if matching:
                costs.append(matching[0])
            elif key == "patch":
                costs.append(self.search["patches"][value])
            elif key == "recompute" and value == "selective":
                costs.append(dict(extra_gib=self.search.get("selective_extra_gib")))
            else:
                require(value is True, "missing cost for disabling a switch")
                costs.append(dict(extra_gib=self.search.get("switch_extra_gib", {}).get(key)))
        if self.h100:
            # Preserve the model's claim separately from the measured cost. Never
            # count a speculative memory reduction on top of an observed peak.
            pred = design.estimate_candidate(self.task, measured[-1], answer)
        else:
            pred = design.predict(self.task, measured[-1], trace, costs)
        prediction = dict(
            pred,
            plan_id=pid,
            parent=parent["plan_id"],
            opportunities=ids,
            edits=edits,
            validation=answer["validation"],
        )
        # A deferred design can be revised when the agent obtains more evidence.
        prediction_id = pid if pred["memory"] == "fits" else "deferred-" + digest(prediction)[:16]
        if not self.state.get("predictions", prediction_id):
            prior = sum(p["plan_id"] == pid for p in self.state.rows("predictions"))
            self.state.put("predictions", prediction_id, dict(prediction, revision=prior + 1))
        if pred["memory"] != "fits":
            return dict(deferred=pid, reason=pred)
        self.executor.freeze(child)
        return dict(plan_id=pid, prediction=pred)

    def experiment(self, key, job, answer):
        plan = self.plan(job["plan_id"])
        pid = plan["plan_id"]
        operation = answer["operation"]
        if job.get("operation"):
            require(job["operation"] == operation, "experiment outside assignment")
        if operation == "profile":
            require(self.measurements(pid), "profile needs a valid measurement")
            fields = {}
            if answer.get("capture"):
                fields["capture"] = design.capture_scope(
                    self.task, dict(answer["capture"], reason=answer["reason"])
                )
            if rid := job.get("run_id"):
                prior = self.state.get("experiments", rid)
                require(
                    prior and prior["kind"] == "profile" and prior["plan_id"] == pid,
                    "invalid follow-up",
                )
                fields["follow_up_of"] = rid
            reserve = self.executor.pair_cost if self.leader != self.baseline else 1
            run = self.executor.run(plan, "profile", key, reserve=reserve, **fields)
            return dict(
                run_id=run["run_id"],
                valid=run["valid"],
                request=run.get("trace", {}).get("measurement_request"),
            )
        # A newly screened branch already has an independent, unprofiled trial.
        # Let the coordinator challenge the incumbent without inventing an edit.
        branch = (
            self.executor.worker.live
            and not plan["parent_plan_id"]
            and pid != self.baseline
            and operation == "retest"
            and self.measurements(pid, "screen")
        )
        require(branch or plan["parent_plan_id"], "candidate required")
        base = self.plan(self.baseline)
        incumbent = self.plan(self.leader)
        parent = base if branch else self.plan(plan["parent_plan_id"])
        controls = {p["plan_id"]: p for p in (base, incumbent, parent)}
        if operation == "trial":
            pred = self.state.get("predictions", pid)
            require(pred and pred["memory"] == "fits", "missing capacity evidence")
            trial = self.executor.trial(
                plan, pred, self.executor.pair_cost * (1 + len(controls)), label=key
            )
            return dict(trial=trial and trial["run_id"])
        require(
            operation == "retest" and (branch or self.measurements(pid, "trial")),
            "valid trial required for retest",
        )
        if self.state.get("promotions", key):
            return dict(promoted=pid)
        require(pid != self.leader, "already incumbent")
        wins = self.executor.confirm(plan, controls, base, incumbent, label=key)
        if wins:
            self.state.put("promotions", key, dict(plan_id=pid, previous=incumbent["plan_id"]))
        return dict(promoted=pid if wins else None)

    def dispatch(self, key, jobs):
        require(self.baseline, "freeze a measured baseline first")
        require(isinstance(jobs, list) and 1 <= len(jobs) <= 8, "expected 1 to 8 jobs")
        for job in jobs:
            require(
                isinstance(job, dict)
                and job["role"] in ("attribution", "design", "experiment")
                and isinstance(job["goal"], str)
                and job["goal"].strip(),
                "invalid job",
            )
            self.plan(job["plan_id"])
            if "run_id" in job or job["role"] == "attribution":
                require(
                    isinstance(job.get("run_id"), str) and job["run_id"], "expected a run_id string"
                )
        answers = self.ask(key, jobs)
        records = []
        for i, (job, answer) in enumerate(zip(jobs, answers)):
            job_key = f"{key}-{i}"
            record = self.state.get("job_results", job_key)
            if not record:
                try:
                    if answer.get("defer"):
                        result = dict(
                            deferred=True, measurement_request=answer.get("measurement_request")
                        )
                    elif job["role"] == "attribution":
                        result = self.attribute(job, answer)
                    elif job["role"] == "design":
                        result = self.design(job, answer)
                    else:
                        result = self.experiment(job_key, job, answer)
                except Conflict:
                    raise
                except (KeyError, ValueError, TypeError, SyntaxError, BudgetExhausted) as error:
                    result = dict(rejected=str(error))
                record = self.state.put(
                    "job_results", job_key, dict(job=job, reason=answer["reason"], result=result)
                )
            records.append(record)
        return records

    def finish(self):
        if not self.baseline:
            if not self.executor.reference or (
                self.executor.worker.live
                and (
                    not self.diverse_screen()
                    or not any(
                        r["valid"] and r["kind"] == "screen" for r in self.state.rows("experiments")
                    )
                )
            ):
                return self.executor.finish(None, "blocked_no_baseline")
            self.lock_baseline()
        return self.executor.deliver(self.plan(self.baseline), self.plan(self.leader))

    def drive(self):
        # Each turn starts with a new snapshot. Resume a committed action before asking again.
        for index in range(len(self.state.rows("turns")), self.search["max_decisions"]):
            key = f"turn-{index}"
            if not self.state.get("choices", key) and not self.executor.worker.affordable(1):
                self.executor.note("limit", "budget")
                return self.finish()
            answer = self.ask(key, [dict(role="coordinator")])[0]
            action = answer.get("action")
            if action == "finish":
                self.executor.note(key, "finish_requested", reason=answer["reason"])
                return self.finish()
            try:
                if action == "screen":
                    result = self.screen(answer["layouts"])
                elif action == "baseline":
                    result = dict(baseline=self.lock_baseline())
                elif action == "dispatch":
                    result = self.dispatch(key + "-jobs", answer["jobs"])
                else:
                    raise ValueError("unknown coordinator action")
            except Conflict:
                raise
            except (KeyError, ValueError, TypeError, BudgetExhausted) as error:
                result = dict(rejected=str(error))
            self.state.put(
                "turns", key, dict(id=key, action=action, reason=answer["reason"], result=result)
            )
        self.executor.note("limit", "max_decisions")
        return self.finish()
