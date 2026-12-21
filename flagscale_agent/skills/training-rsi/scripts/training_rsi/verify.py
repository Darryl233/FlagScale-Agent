"""Only this module turns measured windows into comparable training results."""

from __future__ import annotations

import math
from statistics import mean, pstdev

from .state import digest
from .task import number, require


def validate_run(task, plan, order, receipt, reference=None):
    """Validate raw evidence. A successful launch alone is never a timing result."""
    require(
        receipt["status"] == "passed" and not receipt.get("errors"),
        receipt.get("reason") or "launcher_failed",
    )
    for key, expected in (
        ("plan_id", plan["plan_id"]),
        ("run_id", order["run_id"]),
        ("workload_id", task["workload_id"]),
        ("config_id", plan["config_id"]),
    ):
        require(receipt[key] == expected, f"{key}_mismatch")
    if order["kind"] == "profile":
        require(receipt["profiler"] is True, "profile_disabled")
        require(
            sorted(receipt["captured_ranks"]) == sorted(order["capture"]["global_ranks"]),
            "incomplete_capture",
        )
        require(receipt.get("trace"), "empty_trace")
        return {"trace": receipt["trace"]}
    world = task["cluster"]["world_size"]
    require(
        len(receipt["devices"]) == world and len(set(receipt["devices"])) == world, "missing_rank"
    )
    require(receipt["environment"] and receipt["initial_id"], "missing_identity")
    if reference:
        for key in ("devices", "environment", "initial_id"):
            require(receipt[key] == reference[key], f"{key}_mismatch")
    require(digest(receipt["layout"]) == digest(plan["layout"]), "layout_not_applied")
    require(digest(receipt["edits"]) == digest(plan["edits"]), "change_not_applied")
    require(receipt["profiler"] is False, "profiled_timing")
    caps = task["cluster"]["capacity_gib"]
    observed = receipt.get("capacity_gib", caps)
    require(len(observed) == world, "missing_rank_capacity")
    caps = [min(c, number(v, "capacity", minimum=0.001)) for c, v in zip(caps, observed)]
    peaks = receipt["peak_gib"]
    require(len(peaks) == world, "missing_rank_peak")
    for rank, (p, c) in enumerate(zip(peaks, caps)):
        require(number(p, "peak", minimum=0.000001) <= c, f"oom_rank_{rank}")
    m = task["measurement"]
    smoke = order["kind"] == "smoke"
    n = 3 if smoke else m["warmup_updates"] + m["timed_updates"]
    updates = receipt["updates"]
    require(len(updates) == n, "incomplete_updates")
    gbs = task["update"]["global_batch_size"]
    errors = {}
    for i, row in enumerate(updates):
        require(
            row["iteration"] == i + 1 and row["samples"] == gbs and row["skipped"] is False,
            "update_progress_mismatch",
        )
        require(row["sample_id"], "missing_sample_identity")
        number(row["tokens"], "effective_tokens", integer=True, minimum=1)
        if reference:
            ref = reference["updates"][i]
            require(
                (row["sample_id"], row["tokens"]) == (ref["sample_id"], ref["tokens"]),
                "sample_sequence_mismatch",
            )
        for check in task["numerics"]["checks"]:
            metric = check["metric"]
            value = row[metric]
            require(type(value) in (float, int) and math.isfinite(value), f"nonfinite_{metric}")
            if reference:
                target = ref[metric]
                delta = abs(value - target)
                errors[metric] = max(errors.get(metric, 0), delta)
                require(
                    delta <= check["atol"] + check["rtol"] * abs(target),
                    f"numerical_error_{metric}",
                )
    result = dict(
        peak_gib=peaks,
        capacity_gib=caps,
        headroom_gib=[c - p for c, p in zip(caps, peaks)],
        errors=errors,
    )
    if smoke:
        return result
    start = m["warmup_updates"]
    win = receipt["window"]
    require(
        win["start"] == start + 1 and win["count"] == n - start and win["drained"] is True,
        "window_mismatch",
    )
    elapsed = number(win["elapsed_ms"], "elapsed_ms", minimum=0.000001)
    times = [number(u["step_ms"], "step_ms", minimum=0.000001) for u in updates[start:]]
    return dict(
        **result,
        mean_ms=elapsed / (n - start),
        within_run_sd_ms=pstdev(times),
        tokens_s=sum(u["tokens"] for u in updates[start:]) * 1000 / elapsed,
    )


def compare(pairs, measurement):
    """Pairs contain (control, candidate), even when the order was BA."""
    require(len(pairs) >= measurement["pairs"], "insufficient_pairs")
    run_ids = [run["run_id"] for pair in pairs for run in pair]
    require(len(set(run_ids)) == 2 * len(pairs), "duplicate_run")
    for i, pair in enumerate(pairs):
        for arm, run in zip("AB", pair):
            require(
                run["valid"]
                and run["kind"] == "retest"
                and run["arm"] == arm
                and run["pair_index"] == i
                and run["series_id"] == pairs[0][0]["series_id"]
                and run["plan_id"] == pairs[0]["AB".index(arm)]["plan_id"],
                "invalid_pair",
            )
    a, b = ([p[j]["mean_ms"] for p in pairs] for j in (0, 1))
    threshold = max(measurement["min_delta_ms"], max(a) - min(a), max(b) - min(b))
    savings = [x - y for x, y in zip(a, b)]
    return dict(
        control=pairs[0][0]["plan_id"],
        candidate=pairs[0][1]["plan_id"],
        run_ids=run_ids,
        control_ms=a,
        candidate_ms=b,
        savings_ms=savings,
        noise_ms=threshold,
        stable=min(savings) > threshold,
        step_reduction=1 - mean(b) / mean(a),
        throughput_gain=mean(a) / mean(b) - 1,
    )
