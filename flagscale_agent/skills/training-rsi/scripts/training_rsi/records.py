"""Experiment records and validation for measurements and agent-provided findings."""

from __future__ import annotations

import json
import time

import yaml

from . import design, hints, layouts, patches
from .environment import execution_spec, framework_adapter
from .isolation import evidence_file, local_path
from .state import Conflict, digest, publish
from .task import require


def select(row, *keys):
    return {k: row[k] for k in keys if k in row}


class Records:
    def __init__(self, state, *, reader=None):
        self.state = state
        self.task = state.task
        self.search = self.task["search"]
        self.measurement = self.task["measurement"]
        self.execution = execution_spec(self.task)
        self.framework = framework_adapter(self.task)
        self.reader = reader

    def freeze(self, plan):
        pid = plan["plan_id"]
        root = self.state.root / "plans"
        path = local_path(root, root / pid)
        self.state.put("plans", pid, plan)
        publish(path / "manifest.json", plan)
        if "patch" in plan["edits"]:
            publish(path / "changes.patch", self.search["patches"][plan["edits"]["patch"]]["diff"])
        publish(path / "train.yaml", yaml.safe_dump(plan["config"], sort_keys=False))
        return pid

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
        """Return only the current experiment's records and paths to its frozen files."""
        state = self.state
        plans = state.rows("plans")
        runs = state.rows("experiments")
        turns = state.rows("turns")
        completed = {turn["id"] for turn in turns}
        pending = {r["id"]: r for r in state.rows("requests") if r["id"] not in completed}
        files = {}
        boundary = state.root / "evidence"

        def expose(name, data):
            path = local_path(boundary, boundary / name)
            text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=2)
            if not path.exists():
                publish(path, text)
            elif evidence_file(boundary, path).read_bytes() != text.encode("utf-8"):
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
                    edits=plan["edits"],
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

        for turn in turns:
            expose("history/" + turn["id"], turn)
        status = state.status()
        start = state.get("refs", "start")
        end = state.get("refs", "end") or time.time()
        role = job.get("role")
        view = dict(
            id=key,
            task_id=self.task["task_id"],
            role=role,
            hardware=select(
                self.task["hardware"],
                "type",
                "model",
                "bf16_peak_tflops_per_device",
                "require_nvlink",
                "require_rdma",
            ),
            execution=select(self.task["execution"], "type"),
            framework=select(self.task["framework"], "type", "entry_module"),
            assignment=job,
            model=self.task["model"],
            update=self.task["update"],
            initial_state=select(
                self.task["initial_state"], "mode", "seed", "digest", "data_cursor"
            ),
            global_batch_size=self.task["update"]["global_batch_size"],
            cluster=select(
                self.task["cluster"],
                "world_size",
                "capacity_gib",
                "devices_per_node",
                "topology",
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
                "timeout_s",
                "allocation_wait_s",
                "margin_gib",
                "target_ms",
                "profile_ranks",
                "switch_extra_gib",
                "selective_extra_gib",
            ),
            budget=self.task.get("budget", {}),
            used=dict(
                decisions=len(turns),
                runs=status["runs"],
                device_hours=status["device_hours"],
                wall_seconds=round(end - start, 2) if start is not None else 0,
            ),
            pending=status["pending"],
            pending_requests=list(pending.values()),
            outcome=status["outcome"],
            reference=state.get("refs", "reference"),
            formal_reference=state.get("refs", "formal_reference"),
            feedback_to_review=state.rows("reviews")[-12:],
            baseline=self.baseline,
            best=status["best"] if status["outcome"] else self.leader,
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
                    "mfu_pct",
                    "tokens_s",
                    "device_seconds",
                    "capacity_gib",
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
            recent=turns[-4:],
            files=files,
            editable_modules=list(self.search.get("editable_modules", {})),
            patches=[
                dict(name=name, **select(spec, "module", "extra_gib", "observation"))
                for name, spec in self.search.get("patches", {}).items()
            ],
            knowledge=hints.lookup(
                self.reader,
                self.task,
                role,
                assignment=select(job, "role", "plan_id", "run_id", "goal", "operation"),
            ),
        )
        if self.execution.pinned:
            facts = state.get("facts", "cluster") or {}
            if "inventory" in facts:
                view["input_id"] = digest(facts["inventory"])
            view["cluster"].update(
                select(facts, "nodes", "topology", "capabilities", "observed_model")
            )
        if self.framework.LAYOUT_EDITS:
            view["execution_options"] = sorted(self.framework.execution_options(self.task))
        if pid := job.get("plan_id"):
            plan = self.plan(pid)
            view["recompute"] = (
                plan["edits"] if self.framework.LAYOUT_EDITS else plan["config"]["train"]["model"]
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

    def attribute(self, job, answer):
        plan = self.plan(job["plan_id"])
        run = self.state.get("experiments", job["run_id"])
        require(run and run["plan_id"] == plan["plan_id"], "invalid evidence run")
        trace = run.get("trace", {})
        evidence = design.event_index(trace)
        points = []
        for raw in answer.get("points", []):
            require(
                isinstance(raw, dict) and isinstance(raw.get("name"), str) and raw["name"].strip(),
                "missing opportunity name",
            )
            for relation in ("requires", "conflicts"):
                names = raw.get(relation, [])
                require(
                    isinstance(names, list) and all(isinstance(n, str) and n for n in names),
                    "invalid opportunity relation",
                )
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
        task = self.task
        if "module" in answer:
            module = answer["module"]
            spec = self.search.get("editable_modules", {}).get(module)
            require(spec and "patch" not in edits, "undeclared editable module")
            try:
                patch = patches.from_text(
                    module,
                    spec["text"],
                    answer["replacement"],
                    dict(spec, observation=answer["reason"]),
                )
            except SyntaxError as error:
                raise ValueError(f"invalid replacement for {module}: {error}") from error
            name = "draft-" + digest(patch)[:16]
            # Validate a private candidate before registering a generated module.
            registry = {**self.search.get("patches", {}), name: patch}
            task = dict(self.task, search=dict(self.search, patches=registry))
            edits["patch"] = name
        layout = parent["layout"]
        if "layout" in answer:
            require(self.framework.LAYOUT_EDITS, "layout changes unsupported for this framework")
            require(
                isinstance(answer["layout"], dict)
                and set(answer["layout"]) == set(layouts.FIELDS) | {"mbs"},
                "specify all axes and mbs",
            )
            layout = layouts.check_layout(self.task, answer["layout"])
        require(edits or layout != parent["layout"], "empty design")
        child = layouts.make_plan(task, layout, edits, parent, ids)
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
            if self.framework.LAYOUT_EDITS:
                continue
            matching = [s for s in trace.get("opportunities", []) if s.get("edits") == {key: value}]
            if matching:
                costs.append(matching[0])
            elif key == "patch":
                costs.append(task["search"]["patches"][value])
            elif key == "recompute" and value == "selective":
                costs.append(dict(extra_gib=self.search.get("selective_extra_gib")))
            else:
                require(value is True, "missing cost for disabling a switch")
                costs.append(dict(extra_gib=self.search.get("switch_extra_gib", {}).get(key)))
        if self.framework.LAYOUT_EDITS:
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
        if "module" in answer:
            self.state.put("generated_patches", name, dict(name=name, patch=patch))
            self.search.setdefault("patches", {})[name] = patch
        self.freeze(child)
        return dict(plan_id=pid, prediction=pred)
