"""Return synthetic measurement receipts for explicit replay cases."""

from __future__ import annotations

from ..state import digest
from ..verify import measurement_for


def run(task, plan, order, work):
    layout = plan["layout"]
    m = measurement_for(task, order)
    rows = task["replay"]["cases"]
    matches = [
        c
        for c in rows
        if all(layout[k] == v for k, v in c["layout"].items())
        and c.get("edits", {}) == plan["edits"]
    ]
    if not matches:
        return dict(status="failed", reason="no_replay_case", device_seconds=0)
    specificity = max(len(c["layout"]) for c in matches)
    selected = [c for c in matches if len(c["layout"]) == specificity]
    if len(selected) != 1:
        return dict(status="failed", reason="ambiguous_replay_case", device_seconds=0)
    case = selected[0]
    world = task["cluster"]["world_size"]
    base = dict(
        status="passed",
        run_id=order["run_id"],
        plan_id=plan["plan_id"],
        config_id=plan["config_id"],
        workload_id=task["workload_id"],
        devices=[f"sim-{r}" for r in range(world)],
        environment="synthetic",
        initial_id=digest(task["initial_state"]),
        layout=layout,
        edits=plan["edits"],
        device_seconds=world * case.get("seconds", 1),
    )
    kind = order["kind"]
    if "failure" in case:
        return dict(base, status="failed", reason=case["failure"])
    if kind == "profile":
        trace = case.get("trace", {"opportunities": []})
        if "follow_up_of" in order:
            trace = case.get("follow_up", {})
        return dict(
            base, profiler=True, captured_ranks=order["capture"]["global_ranks"], trace=trace
        )
    samples = case["step_ms"]
    value = samples[order.get("pair_index", 0) % len(samples)]
    count = m["warmup_updates"] + m["timed_updates"]
    gbs = task["update"]["global_batch_size"]
    updates = []
    for i in range(count):
        metrics = {
            key: values[i % len(values)] for key, values in task["replay"]["metrics"].items()
        }
        metrics.update(case.get("metrics", {}))
        updates.append(
            dict(
                metrics,
                iteration=i + 1,
                step_ms=value,
                samples=gbs,
                sample_id=f"batch-{i}",
                tokens=gbs * task["model"]["seq_length"],
                skipped=False,
            )
        )
    return dict(
        base,
        profiler=False,
        updates=updates,
        peak_gib=case["peak_gib"],
        window=dict(
            start=m["warmup_updates"] + 1,
            count=m["timed_updates"],
            drained=True,
            elapsed_ms=value * m["timed_updates"],
        ),
    )


def prepare_task(task, base):
    from ..task import load_yaml, require

    require(set(task["execution"]) == {"type"}, "unexpected replay configuration")
    require("template" not in task["framework"], "fixtures use embedded templates only")
    if isinstance(task["replay"], str):
        task["replay"] = load_yaml(base / task["replay"])
    require(task["replay"], "replay requires an explicit fixture")


def discover(task, root):
    return task["cluster"]


def execute(task, plan, order, work):
    from ..state import publish

    publish(work / "receipt.json", run(task, plan, order, work))
